"""
Prepare training data for GigaAM v3 streaming fine-tuning.

Downloads Golos and CommonVoice Russian datasets, prepares interview data,
and creates unified training manifests.

Usage:
    python prepare_data.py --download-golos
    python prepare_data.py --download-commonvoice
    python prepare_data.py --prepare-interviews /path/to/interviews
    python prepare_data.py --merge
"""

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from text_norm import GIGAAM_VOCAB_SET, normalize_text

# Backwards compatibility for imports expecting a set
GIGAAM_VOCAB = GIGAAM_VOCAB_SET


def download_golos(data_dir="./data/golos"):
    """Download Golos Russian ASR dataset."""
    os.makedirs(data_dir, exist_ok=True)

    print("Downloading Golos dataset...")
    print("Golos is ~100GB. This will take a while.")
    print()
    print("Option 1: Download from HuggingFace (recommended):")
    print("  pip install datasets")
    print("  python -c \"from datasets import load_dataset; ds = load_dataset('SberDevices/Golos', cache_dir='./data/golos')\"")
    print()
    print("Option 2: Download manually from https://github.com/sber-ai/golos")
    print("  - crowd set: ~1000h")
    print("  - farfield set: ~240h")
    print()
    print("After downloading, run: python prepare_data.py --prepare-golos")


def prepare_golos_manifest(data_dir="./data/golos", output="./data/golos_manifest.jsonl"):
    """Create training manifest from Golos dataset."""
    from datasets import load_dataset

    print("Loading Golos from HuggingFace...")
    ds = load_dataset("SberDevices/Golos", split="train", cache_dir=data_dir)

    manifest = []
    skipped = 0

    for i, sample in enumerate(ds):
        audio = sample["audio"]
        text = normalize_text(sample["text"])

        if not text:
            skipped += 1
            continue

        duration = len(audio["array"]) / audio["sampling_rate"]
        if not (0.5 <= duration <= 30.0):
            skipped += 1
            continue

        # Save audio to disk
        audio_dir = Path(data_dir) / "wavs"
        audio_dir.mkdir(exist_ok=True)
        audio_path = audio_dir / f"golos_{i:08d}.wav"

        if not audio_path.exists():
            import soundfile as sf
            sf.write(str(audio_path), audio["array"], audio["sampling_rate"])

        manifest.append({
            "audio_filepath": str(audio_path),
            "text": text,
            "duration": duration,
        })

        if (i + 1) % 10000 == 0:
            print(f"  Processed {i+1} samples, {len(manifest)} valid, {skipped} skipped")

    with open(output, "w", encoding="utf-8") as f:
        for entry in manifest:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Golos manifest: {len(manifest)} utterances → {output}")


def download_commonvoice(data_dir="./data/commonvoice_ru"):
    """Download Mozilla CommonVoice Russian dataset."""
    print("Downloading CommonVoice Russian...")
    print("Requires HuggingFace token with CommonVoice agreement.")
    print()
    print("  pip install datasets")
    print("  huggingface-cli login")
    print("  python -c \"from datasets import load_dataset; ds = load_dataset('mozilla-foundation/common_voice_17_0', 'ru', split='train', cache_dir='./data/commonvoice_ru')\"")


def prepare_commonvoice_manifest(data_dir="./data/commonvoice_ru", output="./data/cv_manifest.jsonl"):
    """Create training manifest from CommonVoice."""
    from datasets import load_dataset

    print("Loading CommonVoice Russian...")
    ds = load_dataset("mozilla-foundation/common_voice_17_0", "ru", split="train", cache_dir=data_dir)

    manifest = []
    for i, sample in enumerate(ds):
        text = normalize_text(sample["sentence"])
        if not text:
            continue

        audio = sample["audio"]
        duration = len(audio["array"]) / audio["sampling_rate"]
        if not (0.5 <= duration <= 30.0):
            continue

        audio_dir = Path(data_dir) / "wavs"
        audio_dir.mkdir(exist_ok=True)
        audio_path = audio_dir / f"cv_{i:08d}.wav"

        if not audio_path.exists():
            import soundfile as sf
            sf.write(str(audio_path), audio["array"], audio["sampling_rate"])

        manifest.append({
            "audio_filepath": str(audio_path),
            "text": text,
            "duration": duration,
        })

        if (i + 1) % 10000 == 0:
            print(f"  Processed {i+1}")

    with open(output, "w", encoding="utf-8") as f:
        for entry in manifest:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"CommonVoice manifest: {len(manifest)} utterances → {output}")


def prepare_interviews(interviews_dir, output="./data/interview_manifest.jsonl"):
    """Create training manifest from Nova-3 interview transcriptions."""
    manifest = []

    for json_file in sorted(Path(interviews_dir).glob("**/*.json")):
        try:
            data = json.load(open(json_file, encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        utterances = data.get("results", {}).get("utterances", [])
        if not utterances:
            continue

        # We need a corresponding audio file
        audio_candidates = [
            json_file.with_suffix(".wav"),
            json_file.with_suffix(".mp3"),
            json_file.with_suffix(".mp4"),
        ]
        audio_file = next((f for f in audio_candidates if f.exists()), None)

        if not audio_file:
            print(f"  SKIP {json_file.name}: no audio file found")
            continue

        # Extract segments from utterances
        for utt in utterances:
            text = normalize_text(utt.get("transcript", ""))
            if not text or len(text) < 2:
                continue

            start = utt.get("start", 0)
            end = utt.get("end", 0)
            duration = end - start

            if not (0.5 <= duration <= 30.0):
                continue

            manifest.append({
                "audio_filepath": str(audio_file),
                "text": text,
                "duration": duration,
                "offset": start,
            })

    with open(output, "w", encoding="utf-8") as f:
        for entry in manifest:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Interview manifest: {len(manifest)} utterances → {output}")


def merge_manifests(
    output_train="./data/train_manifest.jsonl",
    output_val="./data/val_manifest.jsonl",
    val_ratio=0.02,
    output_streaming_val=None,
    streaming_val_ratio=0.0,
    streaming_val_seed=43,
):
    """Merge all manifests into train/val splits.

    If ``streaming_val_ratio > 0`` and ``output_streaming_val`` is set, a fixed
    deterministic subset is carved out *before* train/val split. Use this split
    only for streaming/cumulative inference metrics (same normalization as train).
    """
    import random

    rng = random.Random(42)

    all_entries = []

    manifests = [
        ("./data/golos_manifest.jsonl", 1.0),
        ("./data/cv_manifest.jsonl", 1.0),
        ("./data/interview_manifest.jsonl", 3.0),  # 3x weight for interviews
    ]

    for path, weight in manifests:
        if not os.path.exists(path):
            print(f"  SKIP {path} (not found)")
            continue
        with open(path, encoding="utf-8") as f:
            entries = [json.loads(line) for line in f]
        # Apply weight by repeating
        repeat = int(weight)
        entries = entries * repeat
        all_entries.extend(entries)
        print(f"  {path}: {len(entries)} entries (weight={weight})")

    streaming_holdout = []
    if streaming_val_ratio > 0 and output_streaming_val:
        rng_sv = random.Random(streaming_val_seed)
        n_sv = int(len(all_entries) * streaming_val_ratio)
        idx = list(range(len(all_entries)))
        rng_sv.shuffle(idx)
        hold_idx = set(idx[:n_sv])
        streaming_holdout = [all_entries[i] for i in sorted(hold_idx)]
        all_entries = [e for i, e in enumerate(all_entries) if i not in hold_idx]
        with open(output_streaming_val, "w", encoding="utf-8") as f:
            for e in streaming_holdout:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(
            f"  Streaming-val holdout: {len(streaming_holdout)} → {output_streaming_val}"
        )

    rng.shuffle(all_entries)

    val_size = int(len(all_entries) * val_ratio)
    val = all_entries[:val_size]
    train = all_entries[val_size:]

    with open(output_train, "w", encoding="utf-8") as f:
        for e in train:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    with open(output_val, "w", encoding="utf-8") as f:
        for e in val:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    total_hours = sum(e["duration"] for e in all_entries) / 3600
    print(f"\nTotal: {len(all_entries)} utterances ({total_hours:.0f} hours)")
    print(f"  Train: {len(train)} → {output_train}")
    print(f"  Val: {len(val)} → {output_val}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-golos", action="store_true")
    parser.add_argument("--download-commonvoice", action="store_true")
    parser.add_argument("--prepare-golos", action="store_true")
    parser.add_argument("--prepare-commonvoice", action="store_true")
    parser.add_argument("--prepare-interviews", type=str, help="Path to interviews dir")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument(
        "--streaming-val-ratio",
        type=float,
        default=0.0,
        help="If >0 with --merge, write this fraction to --output-streaming-val before train/val split.",
    )
    parser.add_argument(
        "--output-streaming-val",
        type=str,
        default="./data/streaming_val_manifest.jsonl",
        help="Manifest for streaming-only evaluation (same text norm as train).",
    )
    args = parser.parse_args()

    if args.download_golos:
        download_golos()
    if args.download_commonvoice:
        download_commonvoice()
    if args.prepare_golos:
        prepare_golos_manifest()
    if args.prepare_commonvoice:
        prepare_commonvoice_manifest()
    if args.prepare_interviews:
        prepare_interviews(args.prepare_interviews)
    if args.merge:
        merge_manifests(
            output_streaming_val=args.output_streaming_val
            if args.streaming_val_ratio > 0
            else None,
            streaming_val_ratio=args.streaming_val_ratio,
        )

    if not any(vars(args).values()):
        parser.print_help()


if __name__ == "__main__":
    main()
