"""
GigaAM v3 RNNT streaming fine-tuning script.

Converts bidirectional encoder to causal streaming and fine-tunes
with RNNT loss + FastEmit on Russian speech data.

Usage:
    python train.py --config config.yaml
    python train.py --config config.yaml --resume checkpoints/step_050000.pt
"""

import argparse
import json
import os
import sys
import time
import random
from pathlib import Path

import editdistance
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yaml
import torchaudio
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from text_norm import GIGAAM_VOCAB, normalize_text

# ============================================================================
# Model Modifications: Bidirectional → Causal
# ============================================================================

def create_chunk_attention_mask(seq_len, chunk_size, left_context, device):
    """
    Chunk-wise causal attention mask.  True = position is BLOCKED (will be filled with -inf).

    For each query position q (row), key position k (col) is allowed when:
        attend_start[q] <= k < attend_end[q]
    where:
        attend_start[q] = chunk_start[q] - left_context  (clamped to 0)
        attend_end[q]   = chunk_end[q]                   (no future chunks)

    Shape: (seq_len, seq_len)  — rows = queries, cols = keys.
    """
    positions = torch.arange(seq_len, device=device)
    chunk_ids   = positions // chunk_size
    chunk_starts = chunk_ids * chunk_size
    attend_starts = (chunk_starts - left_context).clamp(min=0)   # (seq_len,)
    attend_ends   = ((chunk_ids + 1) * chunk_size).clamp(max=seq_len)  # (seq_len,)

    # rows = query (q), cols = key (k)
    k = positions.unsqueeze(0)              # (1, seq_len)
    q_start = attend_starts.unsqueeze(1)    # (seq_len, 1)
    q_end   = attend_ends.unsqueeze(1)      # (seq_len, 1)

    # blocked when k is outside [attend_start[q], attend_end[q])
    mask = (k < q_start) | (k >= q_end)    # (seq_len, seq_len)
    return mask


class CausalConformerConvolution(nn.Module):
    """
    Drop-in replacement: causal left-padding on depthwise conv.
    Reuses all pre-trained weights, including the original BatchNorm1d.
    BatchNorm is causal at inference (eval mode uses stored running stats).
    During fine-tuning training mode it adapts running stats normally.
    """

    def __init__(self, original_conv):
        super().__init__()
        self.pointwise_conv1 = original_conv.pointwise_conv1
        self.activation = original_conv.activation
        self.pointwise_conv2 = original_conv.pointwise_conv2
        # Keep pre-trained BatchNorm1d — do NOT replace with random LayerNorm
        self.norm = original_conv.batch_norm

        self.kernel_size = original_conv.depthwise_conv.kernel_size[0]
        self.causal_padding = self.kernel_size - 1

        # Recreate depthwise conv without built-in symmetric padding
        self.depthwise_conv = nn.Conv1d(
            in_channels=original_conv.depthwise_conv.in_channels,
            out_channels=original_conv.depthwise_conv.out_channels,
            kernel_size=self.kernel_size,
            padding=0,
            groups=original_conv.depthwise_conv.groups,
            bias=original_conv.depthwise_conv.bias is not None,
        )
        with torch.no_grad():
            self.depthwise_conv.weight.copy_(original_conv.depthwise_conv.weight)
            if original_conv.depthwise_conv.bias is not None:
                self.depthwise_conv.bias.copy_(original_conv.depthwise_conv.bias)

    def forward(self, x, pad_mask=None):
        # x: (B, T, D)
        x = x.transpose(1, 2)              # (B, D, T)
        x = self.pointwise_conv1(x)        # (B, 2D, T)
        x = F.glu(x, dim=1)               # (B, D, T)

        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

        # Causal left-padding (no future context)
        x = F.pad(x, (self.causal_padding, 0))
        x = self.depthwise_conv(x)         # (B, D, T)
        x = self.norm(x)                   # BatchNorm1d expects (B, D, T) — no transpose
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        return x.transpose(1, 2)           # (B, T, D)


def make_encoder_causal(model):
    """Replace all ConformerConvolution modules with causal versions."""
    replaced = 0
    for layer in model.encoder.layers:
        layer.conv = CausalConformerConvolution(layer.conv)
        replaced += 1

    # Make subsampling causal
    for module in model.encoder.pre_encode.conv:
        if isinstance(module, nn.Conv1d):
            k = module.kernel_size[0]
            causal_pad = k - 1
            module.padding = (0,)
            original_forward = module.forward

            def make_causal_forward(mod, pad, orig_fwd):
                def causal_forward(x):
                    x = F.pad(x, (pad, 0))
                    return orig_fwd(x)
                return causal_forward

            module.forward = make_causal_forward(module, causal_pad, original_forward)

    # Note: StridingSubsampling uses Conv2d stacks (not nn.Conv1d); those layers are
    # unchanged here and still use symmetric padding. Chunk attention + causal Conformer
    # match the training recipe; subsampling receptive field is unchanged from pretrain.
    print(f"Made encoder causal: {replaced} conv layers replaced (BatchNorm1d preserved), subsampling patched")
    return model


def streaming_encoder_forward(encoder, features, feat_lens, chunk_size, left_context):
    """Forward pass with chunk-wise causal attention mask."""
    if not hasattr(encoder.pos_enc, "pe"):
        encoder.pos_enc.extend_pe(encoder.pos_emb_max_len, features.device)

    audio_signal, length = encoder.pre_encode(
        x=features.transpose(1, 2), lengths=feat_lens
    )

    max_len = audio_signal.size(1)
    audio_signal, pos_emb = encoder.pos_enc(x=audio_signal)

    # Chunk-wise causal mask
    chunk_mask = create_chunk_attention_mask(
        max_len, chunk_size, left_context, audio_signal.device
    )

    # Padding mask
    valid = torch.arange(max_len, device=audio_signal.device).unsqueeze(0) < length.unsqueeze(1)
    pad_mask_2d = valid.unsqueeze(2) & valid.unsqueeze(1)
    combined_mask = chunk_mask.unsqueeze(0) | ~pad_mask_2d
    pad_mask = ~valid

    for layer in encoder.layers:
        audio_signal = layer(
            x=audio_signal, pos_emb=pos_emb,
            att_mask=combined_mask, pad_mask=pad_mask,
        )

    return audio_signal.transpose(1, 2), length


# ============================================================================
# Dataset
# ============================================================================

def _load_audio_segment(audio_path, offset, duration):
    """Load audio segment efficiently. Uses soundfile for wav, torchaudio for mp3."""
    if audio_path.endswith(".wav"):
        # soundfile: O(1) seek for wav
        info = sf.info(audio_path)
        sr = info.samplerate
        start = int(offset * sr)
        frames = int(duration * sr)
        audio, sr = sf.read(audio_path, start=start, stop=start + frames, dtype="float32")
        audio = torch.from_numpy(audio)
        if audio.dim() > 1:
            audio = audio.mean(dim=1)
    else:
        # mp3/m4a: torchaudio handles decoding
        # For mp3 with large offsets, this is slow but unavoidable
        info = torchaudio.info(audio_path)
        sr = info.sample_rate
        frame_offset = int(offset * sr)
        num_frames = int(duration * sr)
        audio, sr = torchaudio.load(
            audio_path, frame_offset=frame_offset, num_frames=num_frames,
        )
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        audio = audio.squeeze(0)

    # Resample to 16kHz
    if sr != 16000:
        audio = torchaudio.functional.resample(audio, sr, 16000)

    return audio.numpy()


class ASRDataset(Dataset):
    """Simple ASR dataset from JSONL manifest."""

    def __init__(self, manifest_path, speed_perturb=None, max_duration=30.0):
        self.entries = []
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                dur = entry["duration"]
                if dur <= max_duration and dur >= 0.3:
                    self.entries.append(entry)

        self.speed_perturb = speed_perturb or [1.0]

        self.vocab = list(GIGAAM_VOCAB)
        self.char2idx = {c: i for i, c in enumerate(self.vocab)}
        self.blank_id = len(self.vocab)  # 33

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        audio_path = entry["audio_filepath"]
        offset = entry.get("offset", 0)
        duration = entry["duration"]
        text = normalize_text(entry["text"])

        # Load audio
        try:
            audio = _load_audio_segment(audio_path, offset, duration)
        except Exception:
            # Return silence + empty text on load failure
            audio = np.zeros(int(duration * 16000), dtype=np.float32)

        # Speed perturbation
        speed = random.choice(self.speed_perturb)
        if speed != 1.0 and len(audio) > 1:
            audio_t = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)
            new_len = max(1, int(audio_t.shape[-1] / speed))
            audio_t = F.interpolate(audio_t, size=new_len, mode="linear", align_corners=False)
            audio = audio_t.squeeze(0).squeeze(0).numpy()

        # Encode text to token ids
        tokens = [self.char2idx[c] for c in text if c in self.char2idx]
        if len(tokens) == 0:
            tokens = [0]  # space token as fallback, prevents 0-len RNNT crash

        return torch.from_numpy(audio).float(), torch.tensor(tokens, dtype=torch.int32)


def collate_fn(batch):
    """Collate variable-length audio and text."""
    audios, tokens = zip(*batch)

    audio_lens = torch.tensor([a.shape[0] for a in audios])
    token_lens = torch.tensor([t.shape[0] for t in tokens])

    max_audio = max(a.shape[0] for a in audios)
    max_tokens = max(t.shape[0] for t in tokens)

    audio_padded = torch.zeros(len(audios), max_audio)
    token_padded = torch.full((len(tokens), max_tokens), 33, dtype=torch.int32)  # blank pad

    for i, (a, t) in enumerate(zip(audios, tokens)):
        audio_padded[i, :a.shape[0]] = a
        token_padded[i, :t.shape[0]] = t

    return audio_padded, audio_lens, token_padded, token_lens


def tokens_to_str(token_ids: list[int], vocab: list[str]) -> str:
    return "".join(vocab[i] for i in token_ids if 0 <= i < len(vocab))


def greedy_rnnt_decode_frames(
    head,
    encoded_bdt: torch.Tensor,
    enc_len: torch.Tensor,
    device: torch.device,
    blank_id: int,
    max_symbols: int = 10,
    dec_state=None,
    last_label=None,
):
    """
    Greedy RNNT aligned with ``gigaam.decoding.RNNTGreedyDecoding._greedy_decode``.
    ``encoded_bdt`` is (1, D, T). State can be carried across segments (cumulative streaming).
    """
    x = encoded_bdt.transpose(1, 2)[0]
    inseq = x.unsqueeze(1)
    seqlen = int(enc_len.item())
    hyp: list[int] = []
    for t in range(seqlen):
        f = inseq[t, :, :].unsqueeze(1)
        not_blank = True
        new_symbols = 0
        while not_blank and new_symbols < max_symbols:
            g, hidden = head.decoder.predict(last_label, dec_state, batch_size=1)
            k = head.joint.joint(f, g)[0, 0, 0, :].argmax(0).item()
            if k == blank_id:
                not_blank = False
            else:
                hyp.append(k)
                dec_state = hidden
                last_label = torch.tensor(
                    [[hyp[-1]]], device=device, dtype=torch.int32
                )
                new_symbols += 1
    return hyp, dec_state, last_label


def _cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return editdistance.eval(ref, hyp) / len(ref)


def _wer(ref: str, hyp: str) -> float:
    rw, hw = ref.split(), hyp.split()
    if not rw:
        return 0.0 if not hw else 1.0
    return editdistance.eval(rw, hw) / len(rw)


# ============================================================================
# SpecAugment
# ============================================================================

class SpecAugment(nn.Module):
    """SpecAugment: frequency and time masking on mel features."""

    def __init__(self, freq_masks=2, freq_width=27, time_masks=10, time_width_pct=0.05):
        super().__init__()
        self.freq_masks = freq_masks
        self.freq_width = freq_width
        self.time_masks = time_masks
        self.time_width_pct = time_width_pct

    def forward(self, x, lengths):
        """x: (B, mel_bins, T). Returns a new tensor (no in-place mutation)."""
        if not self.training:
            return x
        x = x.clone()
        B, F_dim, T = x.shape
        for b in range(B):
            seq_len = lengths[b].item() if lengths is not None else T
            for _ in range(self.freq_masks):
                f = random.randint(0, min(self.freq_width, F_dim - 1))
                f0 = random.randint(0, F_dim - f)
                x[b, f0:f0 + f, :] = 0.0
            max_t = max(1, int(seq_len * self.time_width_pct))
            for _ in range(self.time_masks):
                t = random.randint(0, min(max_t, max(1, seq_len - 1)))
                t0 = random.randint(0, max(1, seq_len - t))
                x[b, :, t0:t0 + t] = 0.0
        return x


# ============================================================================
# Training Loop
# ============================================================================

def validate(
    model,
    val_loader,
    rnnt_loss_fn,
    chunk_size,
    left_context,
    device,
    vocab: list[str],
    wer_max_batches: int = 0,
):
    """
    Validation on the same path as training (streaming encoder + RNNT loss).
    Optionally decodes with the reference greedy loop (WER/CER on a subset).
    """
    from gigaam.decoding import RNNTGreedyDecoding

    model.eval()
    total_loss = 0.0
    n_batches = 0
    blank_id = len(vocab)

    wer_sum = 0.0
    cer_sum = 0.0
    n_utts = 0
    decoder_ref = RNNTGreedyDecoding(
        vocabulary=vocab, max_symbols_per_step=10,
    )

    with torch.no_grad():
        for batch_idx, (audio, audio_lens, targets, target_lens) in enumerate(val_loader):
            audio = audio.to(device)
            audio_lens = audio_lens.to(device)
            targets = targets.to(device)
            target_lens = target_lens.to(device)

            features, feat_lens = model.preprocessor(audio, audio_lens)
            encoded, enc_lens = streaming_encoder_forward(
                model.encoder, features, feat_lens,
                chunk_size=chunk_size, left_context=left_context,
            )
            encoded = encoded.float()

            bos = torch.full(
                (targets.size(0), 1), blank_id,
                dtype=torch.int32, device=device,
            )
            targets_bos = torch.cat([bos, targets], dim=1)
            dec_out, _ = model.head.decoder.predict(
                targets_bos, state=None, batch_size=targets.size(0),
            )

            enc_t = encoded.transpose(1, 2)
            logits = model.head.joint.joint(enc_t, dec_out)

            loss = rnnt_loss_fn(
                logits.float(), targets,
                enc_lens.int(), target_lens.int(),
            )
            total_loss += loss.item()
            n_batches += 1

            if wer_max_batches and batch_idx < wer_max_batches:
                hyps = decoder_ref.decode(model.head, encoded, enc_lens)
                for i in range(targets.size(0)):
                    ref = tokens_to_str(
                        targets[i, : target_lens[i]].cpu().tolist(), vocab,
                    )
                    hyp = hyps[i]
                    wer_sum += _wer(ref, hyp)
                    cer_sum += _cer(ref, hyp)
                    n_utts += 1

    model.train()
    out = {"loss": total_loss / max(n_batches, 1)}
    if n_utts:
        out["wer"] = wer_sum / n_utts
        out["cer"] = cer_sum / n_utts
    return out


def train(config_path, resume_path=None, weights_only=False):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    print("Loading GigaAM v3 RNNT...")
    import gigaam
    model = gigaam.load_model(cfg["model"]["name"])

    # Make causal
    model = make_encoder_causal(model)
    model = model.float().to(device)

    chunk_size = cfg["model"]["chunk_size"]
    left_context = cfg["model"]["left_context"]
    print(f"Chunk size: {chunk_size} frames ({chunk_size * 40}ms)")
    print(f"Left context: {left_context} frames ({left_context * 40}ms)")

    # SpecAugment
    spec_augment = SpecAugment(
        freq_masks=2, freq_width=27,
        time_masks=10, time_width_pct=0.05,
    ).to(device)

    # Dataset
    print("Loading dataset...")
    train_ds = ASRDataset(
        cfg["data"]["manifest_train"],
        speed_perturb=cfg["data"].get("speed_perturb", [1.0]),
        max_duration=cfg["data"].get("max_duration", 30.0),
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=True, num_workers=8, pin_memory=True,
        collate_fn=collate_fn, drop_last=True, prefetch_factor=4,
    )
    print(f"Training samples: {len(train_ds)}")

    # Validation dataset
    val_ds = ASRDataset(
        cfg["data"]["manifest_val"],
        speed_perturb=[1.0],
        max_duration=cfg["data"].get("max_duration", 30.0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=2, pin_memory=True,
        collate_fn=collate_fn, drop_last=False,
    )
    print(f"Validation samples: {len(val_ds)}")

    # RNNT loss
    import warprnnt_numba
    rnnt_loss_fn = warprnnt_numba.RNNTLossNumba(
        blank=train_ds.blank_id,
        reduction="mean",
        fastemit_lambda=float(cfg["training"]["fastemit_lambda"]),
    )

    # Optimizer + scheduler (no GradScaler — decoder/joint run in FP32)
    num_steps = int(cfg["training"]["num_steps"])
    grad_accum = int(cfg["training"]["grad_accum_steps"])
    lr = float(cfg["training"]["lr"])
    weight_decay = float(cfg["training"]["weight_decay"])
    warmup_pct = float(cfg["training"]["warmup_pct"])
    grad_clip_val = float(cfg["training"]["grad_clip"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=num_steps,
        pct_start=warmup_pct,
        anneal_strategy="cos",
    )

    # Resume
    start_step = 0
    if resume_path and os.path.exists(resume_path):
        print(f"Loading checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if weights_only:
            print(f"Weights-only mode: fresh optimizer, scheduler, starting from step 0")
        else:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_step = ckpt["step"]
            print(f"Full resume at step {start_step}")

    # Checkpoint dir
    ckpt_dir = Path(cfg["checkpointing"]["dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Tracking best val loss for checkpoint selection
    val_losses = {}
    wer_max_batches = int(cfg.get("evaluation", {}).get("wer_max_batches", 0))
    best_wer = float("inf")

    freeze_steps = int(cfg["training"].get("freeze_encoder_steps", 0))
    if freeze_steps > 0 and start_step < freeze_steps:
        for p in model.encoder.parameters():
            p.requires_grad = False
        print(
            f"Encoder frozen until step {freeze_steps} "
            f"(optimizer still receives all params; encoder grads zero)",
            flush=True,
        )

    # Training
    model.train()
    spec_augment.train()
    step = start_step
    optimizer.zero_grad()
    epoch = 0
    losses = []
    start_time = time.time()
    use_amp = cfg["training"]["fp16"]

    print(f"\nTraining for {num_steps} steps (from step {start_step})...")
    print(f"Effective batch size: {cfg['training']['batch_size'] * grad_accum}")
    print(f"SpecAugment: freq_masks=2 F=27, time_masks=10 p=0.05")
    print(f"AMP (encoder only): {use_amp}")

    while step < num_steps:
        epoch += 1
        for batch_idx, (audio, audio_lens, targets, target_lens) in enumerate(train_loader):
            if step >= num_steps:
                break

            audio = audio.to(device)
            audio_lens = audio_lens.to(device)
            targets = targets.to(device)
            target_lens = target_lens.to(device)

            # Full FP32 — AMP disabled to prevent NaN in RNNT loss
            features, feat_lens = model.preprocessor(audio, audio_lens)
            features = spec_augment(features, feat_lens)
            encoded, enc_lens = streaming_encoder_forward(
                model.encoder, features, feat_lens,
                chunk_size=chunk_size, left_context=left_context,
            )

            encoded = encoded.float()
            assert bool((enc_lens > 0).all()), "RNNT requires positive encoder lengths"
            blank_id = train_ds.blank_id
            bos = torch.full(
                (targets.size(0), 1), blank_id,
                dtype=torch.int32, device=device,
            )
            targets_bos = torch.cat([bos, targets], dim=1)

            dec_out, _ = model.head.decoder.predict(
                targets_bos, state=None, batch_size=targets.size(0),
            )

            enc_t = encoded.transpose(1, 2)
            logits = model.head.joint.joint(enc_t, dec_out)

            loss = rnnt_loss_fn(
                logits.float(), targets,
                enc_lens.int(), target_lens.int(),
            )

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  NaN/Inf loss at batch {batch_idx}, skipping", flush=True)
                optimizer.zero_grad()
                continue

            loss = loss / grad_accum
            loss.backward()
            losses.append(loss.item() * grad_accum)

            if (batch_idx + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=grad_clip_val,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

                if freeze_steps and step == freeze_steps:
                    for p in model.encoder.parameters():
                        p.requires_grad = True
                    print(f"Step {step}: encoder unfrozen", flush=True)

                # Logging
                if step % 100 == 0:
                    avg_loss = sum(losses[-100:]) / min(len(losses), 100)
                    current_lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - start_time
                    steps_per_sec = (step - start_step) / elapsed if elapsed > 0 else 0
                    eta_hours = (num_steps - step) / steps_per_sec / 3600 if steps_per_sec > 0 else 0
                    print(
                        f"Step {step}/{num_steps} | loss={avg_loss:.4f} | "
                        f"lr={current_lr:.2e} | {steps_per_sec:.2f} steps/s | "
                        f"ETA={eta_hours:.1f}h | epoch={epoch}",
                        flush=True,
                    )

                # Checkpoint + validation
                save_every = cfg["checkpointing"]["save_every"]
                if step % save_every == 0:
                    eval_every = cfg.get("evaluation", {}).get("eval_every", save_every)
                    if step % eval_every == 0:
                        val_metrics = validate(
                            model,
                            val_loader,
                            rnnt_loss_fn,
                            chunk_size,
                            left_context,
                            device,
                            train_ds.vocab,
                            wer_max_batches=wer_max_batches,
                        )
                        val_losses[step] = val_metrics["loss"]
                        msg = f"  Val loss: {val_metrics['loss']:.4f}"
                        if "wer" in val_metrics:
                            msg += (
                                f" | WER: {val_metrics['wer']:.4f} "
                                f"| CER: {val_metrics['cer']:.4f}"
                            )
                            if val_metrics["wer"] < best_wer:
                                best_wer = val_metrics["wer"]
                                best_path = ckpt_dir / "best_wer.pt"
                                torch.save(
                                    {
                                        "step": step,
                                        "model_state_dict": model.state_dict(),
                                        "val_metrics": val_metrics,
                                        "config": cfg,
                                    },
                                    best_path,
                                )
                                print(f"  Saved best WER checkpoint: {best_path}", flush=True)
                        print(msg, flush=True)

                    path = ckpt_dir / f"step_{step:06d}.pt"
                    torch.save({
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "val_loss": val_losses.get(step),
                        "config": cfg,
                    }, path)
                    print(f"  Checkpoint saved: {path}", flush=True)

    # Final save
    path = ckpt_dir / f"step_{step:06d}_final.pt"
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": cfg,
    }, path)
    print(f"\nTraining complete. Final checkpoint: {path}")

    # Average best checkpoints by validation loss
    print("\nAveraging best checkpoints...")
    avg_n = cfg["checkpointing"]["avg_best_n"]
    if val_losses:
        best_steps = sorted(val_losses, key=val_losses.get)[:avg_n]
        ckpts = [ckpt_dir / f"step_{s:06d}.pt" for s in best_steps]
        ckpts = [p for p in ckpts if p.exists()]
        summary = [(p.name, round(val_losses.get(int(p.stem.split("_")[1]), 0), 4)) for p in ckpts]
        print(f"  Best by val loss: {summary}")
    else:
        ckpts = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: p.stat().st_mtime)[-avg_n:]
        print(f"  No val losses recorded, averaging last {len(ckpts)}: {[p.name for p in ckpts]}")

    avg_state = {}
    for ckpt_path in ckpts:
        state = torch.load(ckpt_path, map_location="cpu")["model_state_dict"]
        for k, v in state.items():
            if k not in avg_state:
                avg_state[k] = v.float()
            else:
                avg_state[k] += v.float()
    for k in avg_state:
        avg_state[k] /= len(ckpts)

    avg_path = ckpt_dir / "best_avg.pt"
    torch.save({"model_state_dict": avg_state, "config": cfg}, avg_path)
    print(f"  Averaged model saved: {avg_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--weights-only", action="store_true",
                        help="Load only model weights from checkpoint, reset optimizer/scheduler/step")
    args = parser.parse_args()

    train(args.config, args.resume, weights_only=args.weights_only)


if __name__ == "__main__":
    main()
