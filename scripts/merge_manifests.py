"""
Merge all training manifests into final train/val splits.

Usage:
    python merge_manifests.py
"""

import json
import random
import os

random.seed(42)

MANIFESTS = [
    ("/workspace/data/sova_manifest.jsonl", 1),       # SOVA ~82h, weight 1x
    ("/workspace/data/my_manifest.jsonl", 3),          # My interviews ~11h, weight 3x
    ("/workspace/data/other_manifest.jsonl", 2),       # Other interviews ~40h, weight 2x
]

OUTPUT_TRAIN = "/workspace/data/train_manifest.jsonl"
OUTPUT_VAL = "/workspace/data/val_manifest.jsonl"
VAL_RATIO = 0.02


def main():
    all_entries = []

    for path, weight in MANIFESTS:
        if not os.path.exists(path):
            print(f"  SKIP {path} (not found)")
            continue
        with open(path, encoding="utf-8") as f:
            entries = [json.loads(line) for line in f if line.strip()]
        hours = sum(e["duration"] for e in entries) / 3600
        weighted = entries * weight
        all_entries.extend(weighted)
        print(f"  {path}: {len(entries)} segments ({hours:.1f}h) × {weight} = {len(weighted)}")

    random.shuffle(all_entries)

    val_size = max(1, int(len(all_entries) * VAL_RATIO))
    val = all_entries[:val_size]
    train = all_entries[val_size:]

    with open(OUTPUT_TRAIN, "w", encoding="utf-8") as f:
        for e in train:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    with open(OUTPUT_VAL, "w", encoding="utf-8") as f:
        for e in val:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    total_hours = sum(e["duration"] for e in all_entries) / 3600
    print(f"\nTotal: {len(all_entries)} segments ({total_hours:.1f}h)")
    print(f"  Train: {len(train)} → {OUTPUT_TRAIN}")
    print(f"  Val: {len(val)} → {OUTPUT_VAL}")


if __name__ == "__main__":
    main()
