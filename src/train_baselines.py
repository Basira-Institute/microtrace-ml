"""Train and evaluate MobileNetV3-Small and EfficientNet-Lite0 baselines on DeFungi."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.modules["wandb"] = None

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class MicrotraceClassifier(nn.Module):
    """Wraps a timm backbone with embedded ImageNet channel normalization.

    Inputs are expected in [0.0, 1.0] RGB (B, 3, 224, 224) so mobile runtimes
    do not have to duplicate per-backbone mean/std constants.
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = 5,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        pretrained: bool = True,
    ):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=num_classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.backbone(x)


class DeFungiDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label_idx"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(y.tolist())
    return (
        accuracy_score(targets, preds),
        f1_score(targets, preds, average="macro"),
        targets,
        preds,
    )


def train_baseline(
    model_name: str,
    splits_df: pd.DataFrame,
    save_path: Path,
    device: torch.device,
    epochs_head: int = 2,
    epochs_ft: int = 4,
    batch_size: int = 64,
) -> dict:
    classes = sorted(splits_df["label"].unique())
    num_classes = len(classes)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    train_loader = DataLoader(DeFungiDataset(train_df, train_tf), batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(DeFungiDataset(val_df, eval_tf), batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(DeFungiDataset(test_df, eval_tf), batch_size=batch_size, shuffle=False, num_workers=2)

    counts = train_df["label_idx"].value_counts().sort_index().values
    weights = np.sqrt(counts.sum() / (num_classes * counts))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    t_start = time.time()
    cfg = timm.data.resolve_model_data_config(timm.create_model(model_name, pretrained=False))
    model = MicrotraceClassifier(model_name, num_classes, mean=cfg["mean"], std=cfg["std"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.backbone.get_classifier().parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-3, weight_decay=1e-4)
    for ep in range(1, epochs_head + 1):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        val_acc, val_f1, _, _ = evaluate(model, val_loader, device)
        print(f"  [Head {ep}/{epochs_head}] val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)

    for p in model.backbone.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_ft)

    for ep in range(1, epochs_ft + 1):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        sched.step()
        val_acc, val_f1, _, _ = evaluate(model, val_loader, device)
        print(f"  [FT   {ep}/{epochs_ft}] val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    test_acc, test_f1, y_true, y_pred = evaluate(model, test_loader, device)
    macro_p = precision_score(y_true, y_pred, average="macro")
    macro_r = recall_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    elapsed = time.time() - t_start

    return {
        "model_name": model_name,
        "checkpoint": str(save_path),
        "normalization": {"mean": list(cfg["mean"]), "std": list(cfg["std"]), "input_range": "[0, 1]"},
        "val_best_macro_f1": round(float(best_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_precision": round(float(macro_p), 4),
        "test_macro_recall": round(float(macro_r), 4),
        "test_macro_f1": round(float(test_f1), 4),
        "confusion_matrix": cm,
        "per_class": {c: {k: round(float(v), 4) for k, v in report[c].items()} for c in classes},
        "train_seconds": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-csv", type=Path, default=Path("data/defungi_splits.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-metrics", type=Path, default=Path("reports/baseline_metrics.json"))
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_df = pd.read_csv(args.splits_csv)

    results = {
        "mobilenetv3_small_100": train_baseline("mobilenetv3_small_100", splits_df, args.out_dir / "mobilenetv3_small_best.pt", device, epochs_head=2, epochs_ft=4),
        "tf_efficientnet_lite0.in1k": train_baseline("tf_efficientnet_lite0.in1k", splits_df, args.out_dir / "efficientnet_lite0_best.pt", device, epochs_head=2, epochs_ft=3),
    }
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(results, indent=2))
    print(f"Saved metrics to {args.out_metrics}")


if __name__ == "__main__":
    main()
