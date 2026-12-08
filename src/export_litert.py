"""Convert trained PyTorch MicrotraceClassifier checkpoint to LiteRT (.tflite) Float16 & INT8."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.modules["wandb"] = None

import numpy as np
import pandas as pd
import torch
from PIL import Image
import timm

from train_baselines import MicrotraceClassifier


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def export_onnx(model: torch.nn.Module, onnx_path: Path) -> None:
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input_rgb"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )


def convert_onnx_to_tf_saved_model(onnx_path: Path, saved_model_dir: Path) -> None:
    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)
    subprocess.run(
        ["onnx2tf", "-i", str(onnx_path), "-o", str(saved_model_dir), "-osd"],
        check=True,
    )


def convert_saved_model_to_tflite(
    saved_model_dir: Path,
    out_dir: Path,
    stem: str,
    calibration_images: list[Path],
) -> dict:
    import tensorflow as tf

    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}

    # 1. Float16 quantized
    converter_fp16 = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_fp16.target_spec.supported_types = [tf.float16]
    fp16_bytes = converter_fp16.convert()
    fp16_path = out_dir / f"{stem}_fp16.tflite"
    fp16_path.write_bytes(fp16_bytes)
    artifacts["fp16"] = {
        "file": fp16_path.name,
        "size_bytes": len(fp16_bytes),
        "sha256": sha256_file(fp16_path),
    }

    # 2. Full INT8 quantized (representative dataset from val/train split)
    def representative_dataset():
        for p in calibration_images[:120]:
            img = Image.open(p).convert("RGB").resize((224, 224))
            arr = np.asarray(img, dtype=np.float32) / 255.0
            yield [np.expand_dims(arr, axis=0)]

    converter_int8 = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_int8.representative_dataset = representative_dataset
    converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    int8_bytes = converter_int8.convert()
    int8_path = out_dir / f"{stem}_int8.tflite"
    int8_path.write_bytes(int8_bytes)
    artifacts["int8"] = {
        "file": int8_path.name,
        "size_bytes": len(int8_bytes),
        "sha256": sha256_file(int8_path),
    }

    return artifacts


def benchmark_tflite(tflite_path: Path, n_runs: int = 20) -> dict:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    x = np.random.rand(*in_det["shape"]).astype(in_det["dtype"])
    # Warmup
    interp.set_tensor(in_det["index"], x)
    interp.invoke()

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], x)
        interp.invoke()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return {
        "input_shape": [int(v) for v in in_det["shape"]],
        "input_dtype": str(in_det["dtype"]),
        "output_shape": [int(v) for v in out_det["shape"]],
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--stem", default="defungi_classifier")
    args = parser.parse_args()

    cfg = timm.data.resolve_model_data_config(timm.create_model(args.model_name, pretrained=False))
    model = MicrotraceClassifier(args.model_name, num_classes=5, mean=cfg["mean"], std=cfg["std"], pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()

    onnx_path = args.out_dir / f"{args.stem}.onnx"
    saved_dir = args.out_dir / f"{args.stem}_saved_model"
    export_onnx(model, onnx_path)
    convert_onnx_to_tf_saved_model(onnx_path, saved_dir)

    df = pd.read_csv(args.splits_csv)
    cal_imgs = [Path(p) for p in df[df["split"] == "val"]["path"].tolist()]
    artifacts = convert_saved_model_to_tflite(saved_dir, args.out_dir, args.stem, cal_imgs)
    for k, info in artifacts.items():
        info["benchmark"] = benchmark_tflite(args.out_dir / info["file"])

    manifest_path = args.out_dir / f"{args.stem}_manifest.json"
    manifest_path.write_text(json.dumps(artifacts, indent=2))
    print(json.dumps(artifacts, indent=2))


if __name__ == "__main__":
    main()
