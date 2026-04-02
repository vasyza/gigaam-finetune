"""
Prepare interview training manifests from Deepgram Nova-3 transcriptions.

Reads Nova-3 JSON files alongside their audio, segments into utterances,
normalizes text to GigaAM 34-char vocab, and creates JSONL manifest.

Usage:
    python prepare_interviews.py /workspace/data/interviews/my /workspace/data/my_manifest.jsonl
    python prepare_interviews.py /workspace/data/interviews/other /workspace/data/other_manifest.jsonl
"""

import argparse
import json
import os
from pathlib import Path

GIGAAM_VOCAB = set(" абвгдежзийклмнопрстуфхцчшщъыьэюя")


def normalize_text(text):
    text = text.lower().strip()
    text = text.replace("ё", "е").replace("-", " ")
    text = "".join(c for c in text if c in GIGAAM_VOCAB)
    return " ".join(text.split()).strip()


def process_interview(json_path, audio_path, min_dur=0.5, max_dur=30.0):
    """Extract utterance segments from a Nova-3 JSON file."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    utterances = data.get("results", {}).get("utterances", [])
    if not utterances:
        # Try channels format
        channels = data.get("results", {}).get("channels", [])
        if channels:
            words = channels[0].get("alternatives", [{}])[0].get("words", [])
            # Group words into segments by pauses
            segments = []
            current = []
            for w in words:
                if current and (w["start"] - current[-1]["end"]) > 0.5:
                    segments.append(current)
                    current = []
                current.append(w)
            if current:
                segments.append(current)

            utterances = []
            for seg in segments:
                utterances.append({
                    "transcript": " ".join(w.get("punctuated_word", w.get("word", "")) for w in seg),
                    "start": seg[0]["start"],
                    "end": seg[-1]["end"],
                })

    entries = []
    for utt in utterances:
        text = normalize_text(utt.get("transcript", ""))
        if not text or len(text) < 2:
            continue

        start = utt.get("start", 0)
        end = utt.get("end", 0)
        duration = end - start

        if not (min_dur <= duration <= max_dur):
            continue

        entries.append({
            "audio_filepath": str(audio_path),
            "text": text,
            "duration": round(duration, 3),
            "offset": round(start, 3),
        })

    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Directory with .json + .mp3 files")
    parser.add_argument("output", help="Output JSONL manifest path")
    parser.add_argument("--min-dur", type=float, default=0.5)
    parser.add_argument("--max-dur", type=float, default=30.0)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    all_entries = []

    json_files = sorted(input_dir.glob("*.json"))
    print(f"Found {len(json_files)} transcript files in {input_dir}")

    for json_file in json_files:
        # Find matching audio
        audio_file = None
        for ext in [".mp3", ".wav", ".m4a", ".mp4"]:
            candidate = json_file.with_suffix(ext)
            if candidate.exists():
                audio_file = candidate
                break

        if not audio_file:
            print(f"  SKIP {json_file.name}: no audio file")
            continue

        entries = process_interview(json_file, audio_file, args.min_dur, args.max_dur)
        all_entries.extend(entries)

        total_dur = sum(e["duration"] for e in entries)
        print(f"  {json_file.stem}: {len(entries)} segments, {total_dur/60:.1f} min")

    # Write manifest
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for e in all_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    total_hours = sum(e["duration"] for e in all_entries) / 3600
    print(f"\nTotal: {len(all_entries)} segments, {total_hours:.1f} hours → {args.output}")


if __name__ == "__main__":
    main()
