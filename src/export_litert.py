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


def convert_onnx_with_tf_converter(
    onnx_path: Path,
    work_dir: Path,
    out_dir: Path,
    stem: str,
    calibration_images: list[Path],
) -> dict:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calib = np.stack(
        [
            np.asarray(Image.open(p).convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
            for p in calibration_images[:100]
        ],
        axis=0,
    )
    calib_path = out_dir / f"{stem}_calib.npy"
    np.save(calib_path, calib)

    # Use -tb tf_converter so MobileNetV3 HardSwish/HardSigmoid ops convert cleanly
    subprocess.run(
        [
            "onnx2tf",
            "-i", str(onnx_path),
            "-o", str(work_dir),
            "-tb", "tf_converter",
            "-oiqt",
            "-odrqt",
            "-cind", "input_rgb", str(calib_path), "[0.0,0.0,0.0]", "[1.0,1.0,1.0]",
        ],
        check=True,
    )

    fp16_src = next(work_dir.glob("*_float16.tflite"))
    int8_src = next(work_dir.glob("*_integer_quant.tflite"))

    fp16_path = out_dir / f"{stem}_fp16.tflite"
    int8_path = out_dir / f"{stem}_int8.tflite"
    shutil.copyfile(fp16_src, fp16_path)
    shutil.copyfile(int8_src, int8_path)

    return {
        "fp16": {
            "filename": fp16_path.name,
            "size_bytes": fp16_path.stat().st_size,
            "sha256": sha256_file(fp16_path),
        },
        "int8": {
            "filename": int8_path.name,
            "size_bytes": int8_path.stat().st_size,
            "sha256": sha256_file(int8_path),
        },
    }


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
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--stem", default="defungi_mobilenetv3")
    args = parser.parse_args()

    cfg = timm.data.resolve_model_data_config(timm.create_model(args.model_name, pretrained=False))
    model = MicrotraceClassifier(args.model_name, num_classes=5, mean=cfg["mean"], std=cfg["std"], pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()

    onnx_path = args.out_dir / f"{args.stem}.onnx"
    work_dir = args.out_dir / f"{args.stem}_tf_work"
    export_onnx(model, onnx_path)

    df = pd.read_csv(args.splits_csv)
    cal_imgs = [Path(p) for p in df[df["split"] == "val"]["path"].tolist()]
    artifacts = convert_onnx_with_tf_converter(onnx_path, work_dir, args.out_dir, args.stem, cal_imgs)
    for info in artifacts.values():
        info.update(benchmark_tflite(args.out_dir / info["filename"]))

    manifest_path = args.out_dir / "release_manifest.json"
    manifest_path.write_text(json.dumps(artifacts, indent=2))
    print(json.dumps(artifacts, indent=2))


if __name__ == "__main__":
    main()
