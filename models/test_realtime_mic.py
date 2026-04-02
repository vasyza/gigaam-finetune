"""
Real-time streaming ASR from microphone using fine-tuned GigaAM v3 RNNT.

Captures mic audio, buffers 320ms chunks, runs causal encoder + RNNT decoder,
prints transcription in real-time.

Usage:
    python test_realtime_mic.py --checkpoint checkpoints/step_020000.pt
    python test_realtime_mic.py --checkpoint checkpoints/step_020000.pt --device mps
"""

import argparse
import sys
import time
import threading
import queue

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse model modification code from train.py
from train import make_encoder_causal, streaming_encoder_forward

# Audio params
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.32  # 320ms = 8 encoder frames
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)  # 5120 samples

# GigaAM vocab
VOCAB = list(" абвгдежзийклмнопрстуфхцчшщъыьэюя")
BLANK_ID = len(VOCAB)  # 33
IDX2CHAR = {i: c for i, c in enumerate(VOCAB)}


def greedy_decode_rnnt_streaming(model, encoded, enc_len, decoder_state, last_token, device):
    """
    Greedy RNNT decode for a single chunk's encoder output.
    Carries decoder LSTM state across chunks for continuity.

    Returns: (tokens, new_decoder_state, new_last_token)
    """
    tokens = []
    T = enc_len.item()

    for t in range(T):
        enc_frame = encoded[:, :, t:t+1]  # (1, 768, 1)

        # Run decoder step
        decoder_input = torch.tensor([[last_token]], dtype=torch.int32, device=device)
        dec_out, decoder_state = model.head.decoder.predict(
            decoder_input, state=decoder_state, batch_size=1,
        )  # dec_out: (1, 1, 320)

        # Joint
        enc_t = enc_frame.transpose(1, 2)  # (1, 1, 768)
        logits = model.head.joint.joint(enc_t, dec_out)  # (1, 1, 1, 34)

        # Greedy: take argmax
        pred = logits.squeeze().argmax().item()

        # Inner loop: emit tokens until blank
        max_symbols = 10  # safety limit per frame
        for _ in range(max_symbols):
            if pred == BLANK_ID:
                break
            tokens.append(pred)
            last_token = pred

            # Feed emitted token back to decoder
            decoder_input = torch.tensor([[last_token]], dtype=torch.int32, device=device)
            dec_out, decoder_state = model.head.decoder.predict(
                decoder_input, state=decoder_state, batch_size=1,
            )
            logits = model.head.joint.joint(enc_t, dec_out)
            pred = logits.squeeze().argmax().item()

    return tokens, decoder_state, last_token


def load_model(checkpoint_path, device):
    """Load fine-tuned model with causal encoder."""
    import gigaam

    print("Loading GigaAM v3 RNNT...")
    model = gigaam.load_model("v3_rnnt")
    model = make_encoder_causal(model)

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])

    model = model.float().to(device)
    model.eval()

    chunk_size = ckpt.get("config", {}).get("model", {}).get("chunk_size", 8)
    left_context = ckpt.get("config", {}).get("model", {}).get("left_context", 16)

    print(f"Model loaded. Chunk: {chunk_size} frames ({chunk_size * 40}ms), "
          f"left_context: {left_context} frames")

    return model, chunk_size, left_context


def mic_capture_thread(audio_queue, stop_event):
    """Capture microphone audio in a background thread."""
    import sounddevice as sd

    def callback(indata, frames, time_info, status):
        if status:
            print(f"  [mic] {status}", file=sys.stderr)
        audio_queue.put(indata[:, 0].copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SAMPLES,
        callback=callback,
    ):
        print(f"Microphone active ({SAMPLE_RATE}Hz, {CHUNK_DURATION*1000:.0f}ms chunks)")
        stop_event.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()

    device = torch.device(args.device)
    model, chunk_size, left_context = load_model(args.checkpoint, device)

    # Streaming state
    decoder_state = None
    last_token = BLANK_ID
    audio_buffer = np.zeros(0, dtype=np.float32)

    # Audio accumulator for encoder context (left_context needs previous chunks)
    # We keep a rolling buffer of raw audio for the encoder to process with context
    context_samples = int(left_context * 4 * 10 / 1000 * SAMPLE_RATE)  # left_context frames in samples
    audio_history = np.zeros(context_samples, dtype=np.float32)

    audio_queue = queue.Queue()
    stop_event = threading.Event()

    # Start mic capture
    mic_thread = threading.Thread(
        target=mic_capture_thread, args=(audio_queue, stop_event), daemon=True,
    )
    mic_thread.start()

    print("\n--- Streaming ASR (Ctrl+C to stop) ---\n")

    transcript = []
    chunk_times = []

    try:
        while True:
            # Get audio chunk from mic
            try:
                chunk = audio_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            t0 = time.perf_counter()

            # Append context + current chunk for encoder
            # The encoder needs enough audio for subsampling + left context
            audio_with_context = np.concatenate([audio_history, chunk])

            # Update history (keep last context_samples)
            audio_history = audio_with_context[-context_samples:]

            # Run inference
            with torch.no_grad():
                audio_tensor = torch.from_numpy(audio_with_context).float().unsqueeze(0).to(device)
                audio_lens = torch.tensor([len(audio_with_context)], device=device)

                # Feature extraction
                features, feat_lens = model.preprocessor(audio_tensor, audio_lens)

                # Streaming encoder
                encoded, enc_lens = streaming_encoder_forward(
                    model.encoder, features, feat_lens,
                    chunk_size=chunk_size, left_context=left_context,
                )

                # Only decode the NEW frames (skip context frames)
                # Context produced `context_enc_frames` encoder frames
                context_enc_frames = context_samples // (SAMPLE_RATE // 1000 * 40 // 4)
                # Simpler: total enc frames - expected new frames
                total_enc = enc_lens.item()
                new_chunk_enc = chunk_size  # 8 frames for 320ms
                start_frame = max(0, total_enc - new_chunk_enc)

                if start_frame < total_enc:
                    new_encoded = encoded[:, :, start_frame:total_enc]
                    new_enc_len = torch.tensor([total_enc - start_frame], device=device)

                    # RNNT greedy decode
                    tokens, decoder_state, last_token = greedy_decode_rnnt_streaming(
                        model, new_encoded, new_enc_len,
                        decoder_state, last_token, device,
                    )

                    if tokens:
                        text = "".join(IDX2CHAR.get(t, "?") for t in tokens)
                        transcript.append(text)
                        print(text, end="", flush=True)

            elapsed = time.perf_counter() - t0
            chunk_times.append(elapsed)

    except KeyboardInterrupt:
        stop_event.set()
        print("\n\n--- Session ended ---")
        print(f"Full transcript: {''.join(transcript)}")
        if chunk_times:
            avg = sum(chunk_times) / len(chunk_times)
            p50 = sorted(chunk_times)[len(chunk_times) // 2]
            p99 = sorted(chunk_times)[int(len(chunk_times) * 0.99)]
            rtf = avg / CHUNK_DURATION
            print(f"Latency: avg={avg*1000:.1f}ms, p50={p50*1000:.1f}ms, p99={p99*1000:.1f}ms")
            print(f"RTF: {rtf:.3f} ({1/rtf:.1f}x realtime)")


if __name__ == "__main__":
    main()
