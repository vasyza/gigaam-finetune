"""
Convert all mp3 files referenced in manifests to wav for fast random access.
Updates manifest paths in-place.

Usage:
    python convert_mp3_to_wav.py /workspace/data/train_manifest.jsonl /workspace/data/val_manifest.jsonl
"""

import json
import subprocess
import sys
from pathlib import Path


def convert_and_update(manifest_path):
    entries = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            entries.append(json.loads(line))

    converted = 0
    mp3_files = set()

    # Collect unique mp3 files
    for entry in entries:
        p = entry["audio_filepath"]
        if p.endswith(".mp3"):
            mp3_files.add(p)

    print(f"{manifest_path}: {len(mp3_files)} unique mp3 files to convert")

    # Convert each mp3 to wav (16kHz mono)
    for mp3_path in sorted(mp3_files):
        wav_path = mp3_path.rsplit(".", 1)[0] + ".wav"
        if Path(wav_path).exists():
            print(f"  Skip (exists): {wav_path}")
            continue
        print(f"  Converting: {mp3_path}")
        try:
            subprocess.run(
                ["ffmpeg", "-i", mp3_path, "-ar", "16000", "-ac", "1", wav_path,
                 "-y", "-loglevel", "error"],
                check=True,
            )
            converted += 1
        except subprocess.CalledProcessError as e:
            print(f"  FAILED: {mp3_path}: {e}")
            continue

    # Update manifest paths
    updated = 0
    new_entries = []
    for entry in entries:
        p = entry["audio_filepath"]
        if p.endswith(".mp3"):
            wav_path = p.rsplit(".", 1)[0] + ".wav"
            if Path(wav_path).exists():
                entry["audio_filepath"] = wav_path
                entry["sample_rate"] = 16000
                updated += 1
        new_entries.append(entry)

    with open(manifest_path, "w", encoding="utf-8") as f:
        for entry in new_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"  Converted: {converted}, updated paths: {updated}")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        convert_and_update(path)
    print("Done.")
