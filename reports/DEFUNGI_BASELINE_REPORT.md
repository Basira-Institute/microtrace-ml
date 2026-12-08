# DeFungi Baseline Training, Audit & LiteRT Conversion Report

**Repository**: [`Basira-Institute/microtrace-ml`](https://github.com/Basira-Institute/microtrace-ml)
**Dataset**: DeFungi (UCI Machine Learning Repository #773, `CC BY 4.0`)

---

## 1. Dataset Audit & Leakage-Free Split

- **Total images**: `9,114` RGB JPEG patches (`500 × 500` px)
- **Classes**: `H1` (`4,404`), `H2` (`2,334`), `H3` (`819`), `H5` (`818`), `H6` (`739`)
- **Specimen-group leakage prevention**: Filenames follow `<CLASS>_<SPECIMEN_ID><SUBFIELD>_<PATCH>.jpg`. Using `StratifiedGroupKFold` grouped by `<CLASS>_<SPECIMEN_ID>` (`447` unique specimen groups), we produced a **zero-overlap** split:
  - **Train**: `6,473` images (`71.0%`), `318` specimen groups
  - **Validation**: `1,235` images (`13.6%`), `64` specimen groups
  - **Untouched Test**: `1,406` images (`15.4%`), `65` specimen groups

---

## 2. Baseline Model Comparison (Untouched Test Partition)

Both models were trained on Tesla T4 GPU with square-root inverse-frequency class weights (`H1: 0.647, H2: 0.849, H3: 1.700, H5: 1.444, H6: 1.593`), label smoothing (`0.05`), and channel normalization embedded directly in the model graph so mobile runtimes only feed `[0.0, 1.0]` RGB tensors (`224 × 224`).

| Model | Val Macro-F1 | Test Accuracy | Test Macro-Precision | Test Macro-Recall | Test Macro-F1 | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mobilenetv3_small_100` (Selected)** | **0.6770** | **0.6230** | **0.6588** | **0.5988** | **0.5972** | 501.3 s |
| `tf_efficientnet_lite0.in1k` | 0.5937 | 0.5775 | 0.6278 | 0.5648 | 0.5504 | 546.2 s |

### Per-Class Test Metrics (`mobilenetv3_small_100`)

| Class | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| `H1` | 0.8043 | 0.7649 | 0.7841 | 736 |
| `H2` | 0.2540 | 0.4628 | 0.3280 | 242 |
| `H3` | 0.7067 | 0.2208 | 0.3365 | 240 |
| `H5` | 0.6506 | 0.6585 | 0.6545 | 82 |
| `H6` | 0.8785 | 0.8868 | 0.8826 | 106 |

---

## 3. LiteRT Artifacts, Parity & Latency

| Variant | File | Size (Bytes) | SHA-256 | Mean / P95 CPU Latency | PyTorch Max Abs Diff |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Float16 (Recommended)** | `defungi_mobilenetv3_fp16.tflite` | `3,091,876` | `33399ce36fcbf76146fabeec81846d7371ad1cba1c0d03a670924f75c311479c` | **9.49 ms / 16.62 ms** | `0.02398` (pred match) |
| **INT8** | `defungi_mobilenetv3_int8.tflite` | `1,832,592` | `943e4fd7abece4ba8af2c9bf0ce5aa4776943d451f36429fd93d46ba83805769` | `25.65 ms / 40.50 ms` | `5.30709` (HardSwish drift) |

- **Selected Runtime Artifact**: `defungi_mobilenetv3_fp16.tflite` (`[1, 224, 224, 3]` `float32` in `[0.0, 1.0]` -> `[1, 5]` logits).

---

## 4. Known Scientific Limitations

1. **Pre-cropped ROI patches**: DeFungi contains `500×500` ROI crops, not full uncropped microscope fields or bounding-box annotations.
2. **Class imbalance & H2/H3 confusion**: `H2` and `H3` share overlapping hyphal morphology and remain the primary source of confusion on unseen specimen groups (`H2` F1 `0.328`, `H3` F1 `0.337`).
3. **Post-training INT8 degradation**: MobileNetV3's `HardSwish`/`HardSigmoid` activations exhibit quantization drift under post-training INT8 (`max_abs_diff = 5.31`); Float16 is recommended for deployment until QAT is performed.
4. **Decision-support boundary**: Predictions require microscopist review and verification and are not a standalone clinical diagnosis.
