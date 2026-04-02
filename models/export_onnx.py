"""
Export fine-tuned streaming GigaAM v3 RNNT to ONNX.

Usage:
    python export_onnx.py --checkpoint checkpoints/best_avg.pt
    python export_onnx.py --checkpoint checkpoints/best_avg.pt --output ./onnx_streaming
"""

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import make_encoder_causal


def export(checkpoint_path, output_dir="./onnx_streaming"):
    os.makedirs(output_dir, exist_ok=True)

    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt.get("config", {})

    # Load model architecture
    import gigaam
    model_name = cfg.get("model", {}).get("name", "v3_rnnt")
    print(f"Loading {model_name} architecture...")
    model = gigaam.load_model(model_name)
    model = make_encoder_causal(model)

    # Load fine-tuned weights
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    chunk_size = cfg.get("model", {}).get("chunk_size", 8)
    mel_frames = chunk_size * 4 + 8  # 4x subsampling + margin

    # Export encoder
    print("Exporting streaming encoder...")
    dummy_features = torch.zeros(1, 64, mel_frames)
    dummy_lens = torch.tensor([mel_frames], dtype=torch.int64)

    torch.onnx.export(
        model.encoder,
        (dummy_features, dummy_lens),
        f"{output_dir}/encoder.onnx",
        input_names=["audio_signal", "length"],
        output_names=["encoded", "encoded_len"],
        dynamic_axes={
            "audio_signal": {0: "batch", 2: "mel_frames"},
            "length": {0: "batch"},
            "encoded": {0: "batch", 2: "enc_frames"},
            "encoded_len": {0: "batch"},
        },
        opset_version=17,
    )

    # Export decoder
    print("Exporting decoder...")
    dummy_x = torch.tensor([[0]], dtype=torch.int64)
    dummy_h = torch.zeros(1, 1, 320)
    dummy_c = torch.zeros(1, 1, 320)

    torch.onnx.export(
        model.head.decoder,
        (dummy_x, dummy_h, dummy_c),
        f"{output_dir}/decoder.onnx",
        input_names=["x", "h.1", "c.1"],
        output_names=["dec", "h", "c"],
        dynamic_axes={
            "x": {0: "batch"},
            "dec": {0: "batch"},
        },
        opset_version=17,
    )

    # Export joiner
    print("Exporting joiner...")
    dummy_enc = torch.zeros(1, 768, 1)
    dummy_dec = torch.zeros(1, 320, 1)

    torch.onnx.export(
        model.head.joint,
        (dummy_enc, dummy_dec),
        f"{output_dir}/joiner.onnx",
        input_names=["enc", "dec"],
        output_names=["joint"],
        dynamic_axes={
            "enc": {0: "batch"},
            "dec": {0: "batch"},
            "joint": {0: "batch"},
        },
        opset_version=17,
    )

    # Generate tokens.txt
    print("Generating tokens.txt...")
    vocab = list(" абвгдежзийклмнопрстуфхцчшщъыьэюя")
    with open(f"{output_dir}/tokens.txt", "w") as f:
        for i, token in enumerate(vocab):
            f.write(f"{token} {i}\n")
        f.write(f"<blk> {len(vocab)}\n")

    # Quantize encoder
    print("Quantizing encoder to INT8...")
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(
        model_input=f"{output_dir}/encoder.onnx",
        model_output=f"{output_dir}/encoder.int8.onnx",
        weight_type=QuantType.QUInt8,
    )

    # Print sizes
    for f_name in sorted(os.listdir(output_dir)):
        size = os.path.getsize(f"{output_dir}/{f_name}") / 1024 / 1024
        print(f"  {f_name}: {size:.1f} MB")

    print(f"\nExported to {output_dir}/")
    print("Copy to your Mac and test with the streaming inference script.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="./onnx_streaming")
    args = parser.parse_args()

    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
