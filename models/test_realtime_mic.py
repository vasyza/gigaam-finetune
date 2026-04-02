"""
Real-time streaming ASR (mic) and debug utilities for GigaAM v3 RNNT streaming checkpoints.

Training uses chunk-wise *absolute* frame indices for attention. Re-encoding a sliding
window resets those indices and breaks streaming — use a **cumulative** audio buffer and
decode only **new** encoder frames each step (same as validating cumulative simulation).

Usage:
    uv run python models/test_realtime_mic.py --checkpoint checkpoints/step_020000.pt --device cpu
    uv run python models/test_realtime_mic.py --checkpoint ckpt.pt --debug-wav sample.wav --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
import threading
import queue
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Reuse streaming helpers from training
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import (  # noqa: E402
    greedy_rnnt_decode_frames,
    make_encoder_causal,
    streaming_encoder_forward,
    tokens_to_str,
)
from text_norm import GIGAAM_VOCAB  # noqa: E402

SAMPLE_RATE = 16000
# Must match training config: chunk_size encoder frames × 40 ms/frame → audio length
DEFAULT_CHUNK_MS = 320
CHUNK_SAMPLES = int(SAMPLE_RATE * DEFAULT_CHUNK_MS / 1000)

VOCAB = list(GIGAAM_VOCAB)
BLANK_ID = len(VOCAB)


def load_model(checkpoint_path: str, device: torch.device):
    import gigaam

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    model_name = cfg.get("model", {}).get("name", "v3_rnnt")

    print(f"Loading GigaAM RNNT ({model_name})...")
    model = gigaam.load_model(model_name)
    model = make_encoder_causal(model)

    print(f"Loading weights: {checkpoint_path}")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    model = model.float().to(device)
    model.eval()

    mcfg = cfg.get("model", {})
    chunk_size = mcfg.get("chunk_size", 8)
    left_context = mcfg.get("left_context", 16)

    print(
        f"Model loaded. chunk_size={chunk_size} frames ({chunk_size * 40} ms), "
        f"left_context={left_context} frames"
    )
    return model, chunk_size, left_context, ckpt


def _wav_to_mono_float(waveform: torch.Tensor, sr: int) -> np.ndarray:
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    w = waveform.squeeze(0).numpy().astype(np.float32)
    if sr != SAMPLE_RATE:
        import torchaudio

        w = torchaudio.functional.resample(
            torch.from_numpy(w).unsqueeze(0), sr, SAMPLE_RATE
        ).squeeze(0).numpy()
    return w


def transcribe_streaming_full_utterance(
    model,
    audio_np: np.ndarray,
    device: torch.device,
    chunk_size: int,
    left_context: int,
) -> tuple[str, dict]:
    """One forward over full audio: streaming encoder + reference RNNT greedy decode."""
    from gigaam.decoding import RNNTGreedyDecoding

    audio_t = torch.from_numpy(audio_np).float().unsqueeze(0).to(device)
    lens = torch.tensor([audio_np.shape[0]], device=device, dtype=torch.long)
    features, feat_lens = model.preprocessor(audio_t, lens)
    encoded, enc_lens = streaming_encoder_forward(
        model.encoder, features, feat_lens,
        chunk_size=chunk_size, left_context=left_context,
    )
    enc_lens_i = int(enc_lens.item())
    dec = RNNTGreedyDecoding(vocabulary=VOCAB, max_symbols_per_step=10)
    text = dec.decode(model.head, encoded.float(), enc_lens)[0]
    info = {
        "audio_samples": int(audio_np.shape[0]),
        "feat_len": int(feat_lens.item()),
        "enc_len": enc_lens_i,
        "encoded_shape": tuple(encoded.shape),
    }
    assert encoded.size(2) >= enc_lens_i
    return text, info


def transcribe_cumulative_chunks(
    model,
    audio_np: np.ndarray,
    device: torch.device,
    chunk_size: int,
    left_context: int,
    chunk_samples: int,
    max_buffer_seconds: float | None,
) -> tuple[str, dict]:
    """
    Mic-like: append audio, full encode each time, decode only new tail encoder frames.
    Decoder/LSTM state matches a single long utterance.
    """
    max_samples = (
        int(max_buffer_seconds * SAMPLE_RATE) if max_buffer_seconds else None
    )
    prev_enc = 0
    dec_state = None
    last_label = None
    all_ids: list[int] = []
    steps = 0
    for start in range(0, len(audio_np), chunk_samples):
        chunk = audio_np[start : start + chunk_samples]
        buf = audio_np[: start + len(chunk)]
        if max_samples is not None and buf.shape[0] > max_samples:
            buf = buf[-max_samples:]
            prev_enc = 0
            dec_state = None
            last_label = None
            all_ids = []

        audio_t = torch.from_numpy(buf).float().unsqueeze(0).to(device)
        lens = torch.tensor([buf.shape[0]], device=device, dtype=torch.long)
        features, feat_lens = model.preprocessor(audio_t, lens)
        encoded, enc_lens = streaming_encoder_forward(
            model.encoder, features, feat_lens,
            chunk_size=chunk_size, left_context=left_context,
        )
        total_enc = int(enc_lens.item())
        encoded = encoded.float()
        assert total_enc >= prev_enc
        if total_enc > prev_enc:
            tail = encoded[:, :, prev_enc:total_enc]
            tail_len = torch.tensor([total_enc - prev_enc], device=device)
            new_toks, dec_state, last_label = greedy_rnnt_decode_frames(
                model.head,
                tail,
                tail_len,
                device,
                BLANK_ID,
                max_symbols=10,
                dec_state=dec_state,
                last_label=last_label,
            )
            all_ids.extend(new_toks)
        prev_enc = total_enc
        steps += 1

    return tokens_to_str(all_ids, VOCAB), {
        "chunk_steps": steps,
        "final_enc_len": prev_enc,
    }


def run_debug_wav(
    checkpoint: str,
    wav_path: str,
    device: torch.device,
    chunk_samples: int,
    compare_baseline: bool,
    max_buffer_seconds: float | None,
):
    import torchaudio
    import gigaam

    model, chunk_size, left_context, ckpt = load_model(checkpoint, device)
    wav, sr = torchaudio.load(wav_path)
    audio_np = _wav_to_mono_float(wav, sr)

    full_text, info_full = transcribe_streaming_full_utterance(
        model, audio_np, device, chunk_size, left_context,
    )
    chunk_text, info_chunk = transcribe_cumulative_chunks(
        model, audio_np, device, chunk_size, left_context,
        chunk_samples=chunk_samples,
        max_buffer_seconds=max_buffer_seconds,
    )

    print("\n=== Debug (streaming checkpoint) ===")
    print(f"audio_samples={info_full['audio_samples']} feat_len={info_full['feat_len']} "
          f"enc_len={info_full['enc_len']} encoded_shape={info_full['encoded_shape']}")
    print(f"full_utterance_greedy: {full_text!r}")
    print(f"cumulative_chunks ({info_chunk['chunk_steps']} steps): {chunk_text!r}")

    if full_text != chunk_text:
        print(
            "\nWARNING: full vs cumulative transcripts differ — "
            "investigate buffer reset or length handling.",
            file=sys.stderr,
        )
    else:
        print("OK: full-utterance and cumulative chunk decoding match.")

    if compare_baseline:
        mname = ckpt.get("config", {}).get("model", {}).get("name", "v3_rnnt")
        print("\n=== Offline baseline (pretrained bidirectional encoder, no finetune) ===")
        base = gigaam.load_model(mname, fp16_encoder=False, device=str(device))
        base.eval()
        with torch.no_grad():
            ref = base.transcribe(wav_path)
        print(f"pretrained.transcribe ({mname}): {ref!r}")


def mic_loop(
    checkpoint: str,
    device: torch.device,
    chunk_samples: int,
    max_buffer_seconds: float | None,
):
    try:
        import sounddevice as sd
    except ImportError as e:
        raise SystemExit(
            "Mic mode requires sounddevice: pip install sounddevice\n" + str(e)
        ) from e

    model, chunk_size, left_context, _ = load_model(checkpoint, device)

    audio_queue: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    def capture_cb(indata, frames, tinfo, status):
        if status:
            print(f"  [mic] {status}", file=sys.stderr)
        audio_queue.put(indata[:, 0].copy())

    prev_enc = 0
    dec_state = None
    last_label = None
    cumulative = np.zeros(0, dtype=np.float32)
    max_samples = (
        int(max_buffer_seconds * SAMPLE_RATE) if max_buffer_seconds else None
    )

    def worker():
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=chunk_samples,
            callback=capture_cb,
        ):
            print(
                f"Microphone active ({SAMPLE_RATE} Hz, {chunk_samples / SAMPLE_RATE * 1000:.0f} ms blocks)"
            )
            stop_event.wait()

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    print("\n--- Streaming ASR (Ctrl+C to stop) ---\n")

    transcript: list[str] = []
    chunk_times: list[float] = []

    try:
        while True:
            try:
                block = audio_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            cumulative = np.concatenate([cumulative, block])
            if max_samples is not None and cumulative.shape[0] > max_samples:
                cumulative = cumulative[-max_samples:]
                prev_enc = 0
                dec_state = None
                last_label = None
                transcript.clear()

            with torch.no_grad():
                audio_t = torch.from_numpy(cumulative).float().unsqueeze(0).to(device)
                lens = torch.tensor([cumulative.shape[0]], device=device)
                features, feat_lens = model.preprocessor(audio_t, lens)
                encoded, enc_lens = streaming_encoder_forward(
                    model.encoder, features, feat_lens,
                    chunk_size=chunk_size, left_context=left_context,
                )
                total_enc = int(enc_lens.item())
                encoded = encoded.float()
                if total_enc > prev_enc:
                    tail = encoded[:, :, prev_enc:total_enc]
                    tail_len = torch.tensor([total_enc - prev_enc], device=device)
                    new_toks, dec_state, last_label = greedy_rnnt_decode_frames(
                        model.head,
                        tail,
                        tail_len,
                        device,
                        BLANK_ID,
                        dec_state=dec_state,
                        last_label=last_label,
                    )
                    if new_toks:
                        piece = tokens_to_str(new_toks, VOCAB)
                        transcript.append(piece)
                        print(piece, end="", flush=True)
                prev_enc = total_enc

            chunk_times.append(time.perf_counter() - t0)
    except KeyboardInterrupt:
        stop_event.set()
        print("\n\n--- Session ended ---")
        print(f"Full transcript: {''.join(transcript)}")
        if chunk_times:
            avg = sum(chunk_times) / len(chunk_times)
            rtf = avg / (chunk_samples / SAMPLE_RATE)
            print(f"Avg chunk CPU time: {avg * 1000:.1f} ms | RTF≈{rtf:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Fine-tuned .pt checkpoint")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument(
        "--chunk-ms",
        type=int,
        default=DEFAULT_CHUNK_MS,
        help="Mic block size / simulated chunk duration in ms (default 320).",
    )
    p.add_argument(
        "--debug-wav",
        type=str,
        default=None,
        help="Run deterministic debug: full vs cumulative chunk decode on this file.",
    )
    p.add_argument(
        "--compare-offline-baseline",
        action="store_true",
        help="Also run pretrained v3_rnnt.transcribe (bidirectional, no checkpoint).",
    )
    p.add_argument(
        "--max-buffer-seconds",
        type=float,
        default=None,
        help="Trim cumulative buffer to this many seconds (resets decoder state).",
    )
    args = p.parse_args()

    device = torch.device(args.device)
    chunk_samples = int(SAMPLE_RATE * args.chunk_ms / 1000)

    if args.debug_wav:
        run_debug_wav(
            args.checkpoint,
            args.debug_wav,
            device,
            chunk_samples=chunk_samples,
            compare_baseline=args.compare_offline_baseline,
            max_buffer_seconds=args.max_buffer_seconds,
        )
        return

    mic_loop(
        args.checkpoint,
        device,
        chunk_samples=chunk_samples,
        max_buffer_seconds=args.max_buffer_seconds,
    )


if __name__ == "__main__":
    main()
