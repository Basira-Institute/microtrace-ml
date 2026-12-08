# MICROTRACE ML (`microtrace-ml`)

Reusable microscopy computer-vision training, evaluation, and **Google LiteRT** (`.tflite`) conversion pipeline for [**MICROTRACE**](https://github.com/Basira-Institute/microtrace) and downstream laboratory imaging projects.

---

## Repository Structure

```
microtrace-ml/
├── models/
│   ├── defungi_mobilenetv3_fp16.tflite   # Production Float16 LiteRT artifact (3.09 MB)
│   ├── defungi_mobilenetv3_int8.tflite   # Experimental INT8 LiteRT artifact (1.83 MB)
│   └── release_manifest.json             # SHA-256 checksums, shapes, & parity metrics
├── notebooks/
│   └── defungi_training_and_litert_export.ipynb  # Full reproducible Colab GPU notebook
├── reports/
│   ├── DEFUNGI_BASELINE_REPORT.md        # Dataset audit, confusion matrices & limitations
│   └── release_manifest.json
├── src/
│   ├── audit_and_split.py                # UCI #773 download + StratifiedGroupKFold split
│   ├── train_baselines.py                # MobileNetV3-Small & EfficientNet-Lite0 training
│   └── export_litert.py                  # ONNX -> tf_converter -> LiteRT Float16 & INT8
└── requirements.txt
```

---

## Pre-trained LiteRT Artifacts

| Variant | File | Size | SHA-256 | Mean / P95 CPU Latency | PyTorch Max Abs Diff | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **Float16** | `models/defungi_mobilenetv3_fp16.tflite` | `3.09 MB` | `33399ce36fcbf76146fabeec81846d7371ad1cba1c0d03a670924f75c311479c` | **9.49 ms / 16.62 ms** | `0.02398` (exact pred match) | **Recommended** |
| **INT8** | `models/defungi_mobilenetv3_int8.tflite` | `1.83 MB` | `943e4fd7abece4ba8af2c9bf0ce5aa4776943d451f36429fd93d46ba83805769` | `25.65 ms / 40.50 ms` | `5.30709` (HardSwish drift) | Experimental |

### Mobile Preprocessing Contract

ImageNet channel normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) is **embedded inside the `.tflite` graph**, so on-device runtimes only need to:
1. Resize the cropped RGB ROI to `224 × 224`.
2. Normalize pixel values to `[0.0, 1.0]` (`float32`, NHWC tensor `[1, 224, 224, 3]`).
3. Read output logits `[1, 5]` corresponding to `['H1', 'H2', 'H3', 'H5', 'H6']` and apply softmax.

---

## Dataset & Benchmark Results

- **Dataset**: [DeFungi (UCI ML Repository #773)](https://archive.ics.uci.edu/dataset/773/defungi) — `9,114` RGB `500×500` patches across 5 classes (`H1`: 4,404, `H2`: 2,334, `H3`: 819, `H5`: 818, `H6`: 739).
- **Leakage-free split**: `StratifiedGroupKFold` grouped by specimen ID (`447` unique groups) → Train `6,473` (318 groups) / Val `1,235` (64 groups) / Untouched Test `1,406` (65 groups) with **zero specimen overlap**.

| Model | Val Macro-F1 | Test Acc | Test Macro-P | Test Macro-R | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mobilenetv3_small_100`** | **0.6770** | **0.6230** | **0.6588** | **0.5988** | **0.5972** |
| `tf_efficientnet_lite0.in1k` | 0.5937 | 0.5775 | 0.6278 | 0.5648 | 0.5504 |

---

## Quickstart

### Option A: Google Colab (Recommended for Training)
Open `notebooks/defungi_training_and_litert_export.ipynb` in Google Colab, select **T4 GPU** (and click **Save**), and run all cells.

### Option B: Local CLI
```bash
pip install -r requirements.txt

# 1. Download DeFungi & generate leakage-free splits
python src/audit_and_split.py

# 2. Train & evaluate baselines
python src/train_baselines.py

# 3. Export winning checkpoint to LiteRT Float16 & INT8
python src/export_litert.py \
  --model-name mobilenetv3_small_100 \
  --checkpoint checkpoints/mobilenetv3_small_best.pt \
  --splits-csv data/defungi_splits.csv
```

---

## What to Do & What Not to Do (Lessons Learned)

These rules come directly from issues encountered while building and exporting this pipeline on Colab:

1. **NEVER do random image-level splits on DeFungi.**
   - *Why*: Multiple patches share the same specimen/slide prefix (e.g. `H3_6a_3.jpg`, `H3_6a_57.jpg`). Random splitting leaks specimen backgrounds into validation/test and inflates accuracy artificially.
   - *Do*: Always group by `<CLASS>_<SPECIMEN_ID>` using `StratifiedGroupKFold` and assert zero group intersection across splits.

2. **ALWAYS verify CUDA and `nvidia-smi` immediately after switching Colab runtime.**
   - *Why*: Selecting `T4 GPU` in Colab's dialog without clicking **Save** and waiting for the VM to reconnect leaves you on a CPU instance (`+cpu` PyTorch build), turning an 8-minute GPU run into a 30+ minute CPU run.
   - *Do*: Run `!nvidia-smi` and `assert torch.cuda.is_available()` as your first cell before starting training.

3. **Silence `wandb` before importing `timm` in Colab.**
   - *Why*: Installing `onnx2tf` / `ai-edge-litert` can upgrade `protobuf` to `7.x` while the active kernel already has `6.x` loaded, causing `timm` -> `wandb` to crash with `Protobuf Gencode/Runtime VersionError`.
   - *Do*: Set `sys.modules["wandb"] = None` before `import timm` (or restart the runtime after `pip install`).

4. **Do NOT use `onnx2tf`'s default `flatbuffer_direct` backend for MobileNetV3.**
   - *Why*: `flatbuffer_direct` fails strict INT8 quantization on `RELU_0_TO_1` (`HardSigmoid`) and produces FP16 `CONV_2D` tensors that fail `AllocateTensors()` in the LiteRT interpreter.
   - *Do*: Pass `-tb tf_converter` to `onnx2tf` so standard TensorFlow `TFLiteConverter` handles `HardSwish`/`HardSigmoid` cleanly.

5. **Do NOT ship post-training INT8 `MobileNetV3-Small` without QAT.**
   - *Why*: MobileNetV3's `HardSwish`/`HardSigmoid` activations suffer severe post-training INT8 drift (`pt_max_abs_diff = 5.31`, predicted class flipped from `4` to `2` on our test sample), and INT8 was actually *slower* (`25.65 ms`) than Float16 (`9.49 ms`) on CPU.
   - *Do*: Ship **`defungi_mobilenetv3_fp16.tflite`** (`3.09 MB`, `0.024` max abs diff, `9.49 ms` mean latency) or apply Quantization-Aware Training (QAT) before using INT8.

6. **Embed dataset normalization inside the model graph.**
   - *Why*: Duplicating ImageNet `mean`/`std` constants across Python training and Kotlin/Dart mobile code is a classic source of silent accuracy bugs.
   - *Do*: Register `mean` and `std` buffers in `MicrotraceClassifier.forward()` so the `.tflite` contract is always simply `[0.0, 1.0]` RGB.
