# GigaAM v3 RNNT Streaming Fine-tuning

Fine-tunes GigaAM v3 RNNT for cache-aware streaming inference (320ms chunks).

## Setup on Vast.ai

1. Rent an A100 80GB (or 40GB) instance with PyTorch image
2. Upload this folder to the instance
3. Run setup:

```bash
pip install gigaam warprnnt-numba editdistance soundfile kaldi-native-fbank
pip install datasets  # for Golos/CommonVoice download
```

4. Prepare data:

```bash
python prepare_data.py --download-golos --download-commonvoice
python prepare_data.py --prepare-interviews /path/to/interviews
python prepare_data.py --merge
```

5. Train:

```bash
python train.py --config config.yaml
```

6. Export:

```bash
python export_onnx.py --checkpoint checkpoints/best_avg.pt
```

## Expected Results

- Training: ~62 hours on A100 80GB (~$42 on Vast.ai)
- Streaming WER: ~8-9% at 320ms chunks (vs 3.35% offline)
- Inference: ~30ms per chunk on M4 Pro

## Quick verification (single WAV)

Training and mic both use a **cumulative** audio buffer so encoder frame indices match the chunk attention mask (sliding windows are invalid).

```bash
uv run python models/test_realtime_mic.py --checkpoint checkpoints/step_XXXXXX.pt \
  --debug-wav path/to/sample.wav --device cpu
```

You should see `full_utterance_greedy` and `cumulative_chunks` match. Optional: `--compare-offline-baseline` runs pretrained `transcribe()` for comparison only.

## Streaming-only val split (optional)

```bash
python scripts/prepare_data.py --merge --streaming-val-ratio 0.02
```

Writes `data/streaming_val_manifest.jsonl` before the usual train/val shuffle.
