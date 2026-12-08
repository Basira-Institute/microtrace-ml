# MICROTRACE ML (`microtrace-ml`)

Reusable microscopy computer-vision training, evaluation, and **Google LiteRT** (`.tflite`) conversion pipeline for **MICROTRACE** and downstream laboratory imaging projects.

## Repository Structure

```
microtrace-ml/
├── notebooks/       # Reproducible Colab notebooks
├── src/             # Modular dataset audit, training, and LiteRT export scripts
├── models/          # Exported Float16 / INT8 .tflite artifacts + SHA-256 manifests
├── reports/         # Evaluation metrics, confusion matrices, and dataset audits
└── requirements.txt
```

## Dataset: DeFungi (UCI ML Repository #773)

- **Source**: [UCI #773 — DeFungi](https://archive.ics.uci.edu/dataset/773/defungi) (`CC BY 4.0`)
- **Size**: 9,114 RGB microscopy patches (`500×500` px) across 5 coded morphological classes (`H1`, `H2`, `H3`, `H5`, `H6`).
- **Leakage Prevention**: Filenames encode specimen/slide IDs (`<CLASS>_<SPECIMEN_ID><SUBFIELD>_<PATCH>.jpg`). Splits use `StratifiedGroupKFold` grouped by specimen ID (`447` unique groups) across Train (~71%), Validation (~14%), and untouched Test (~15%) with **zero group overlap**.

## Mobile Preprocessing Contract

Exported LiteRT models embed ImageNet channel normalization inside the model graph, so on-device runtimes only need to:
1. Resize RGB image to `224 × 224` (`NHWC` or `NCHW` per model signature).
2. Scale pixel values to `[0.0, 1.0]` (`float32` for Float16/FP32 models, or quantized per tensor scale/zero-point for INT8).
