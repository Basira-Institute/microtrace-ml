"""Download, audit, and create leakage-free specimen-grouped splits for DeFungi (UCI #773)."""

import argparse
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DEFUNGI_URL = "https://archive.ics.uci.edu/static/public/773/defungi.zip"


def download_and_extract(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "defungi.zip"
    extract_dir = data_dir / "extracted"

    if not zip_path.exists():
        print(f"Downloading DeFungi from {DEFUNGI_URL}...")
        urllib.request.urlretrieve(DEFUNGI_URL, zip_path)

    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    return extract_dir


def build_group_aware_splits(extract_dir: Path, out_csv: Path, seed: int = 42) -> dict:
    img_files = sorted(p for p in extract_dir.rglob("*.jpg"))
    records = []
    for p in img_files:
        cls = p.parent.name
        m = re.match(r"^(H\d+)_(\d+)[a-zA-Z]*_(\d+)$", p.stem)
        if m:
            group_id = f"{m.group(1)}_{m.group(2)}"
            subfield = p.stem.rsplit("_", 1)[0]
        else:
            group_id = p.stem.rsplit("_", 1)[0]
            subfield = group_id
        records.append({
            "path": str(p),
            "filename": p.name,
            "label": cls,
            "group_id": group_id,
            "subfield_id": subfield,
        })

    df = pd.DataFrame(records)
    classes = sorted(df["label"].unique())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    df["label_idx"] = df["label"].map(label_to_idx)

    sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf_test.split(df, df["label_idx"], df["group_id"]))
    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].copy()
    df_test["split"] = "test"

    sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf_val.split(df_trainval, df_trainval["label_idx"], df_trainval["group_id"]))
    df_train = df_trainval.iloc[train_idx].copy()
    df_train["split"] = "train"
    df_val = df_trainval.iloc[val_idx].copy()
    df_val["split"] = "val"

    splits_df = pd.concat([df_train, df_val, df_test], ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(out_csv, index=False)

    assert len(set(df_train["group_id"]) & set(df_val["group_id"])) == 0
    assert len(set(df_train["group_id"]) & set(df_test["group_id"])) == 0
    assert len(set(df_val["group_id"]) & set(df_test["group_id"])) == 0

    return {
        "total_images": len(df),
        "classes": classes,
        "unique_specimen_groups": int(df["group_id"].nunique()),
        "splits": {
            name: {
                "count": len(sub),
                "groups": int(sub["group_id"].nunique()),
                "class_counts": dict(sorted(Counter(sub["label"]).items())),
            }
            for name, sub in [("train", df_train), ("val", df_val), ("test", df_test)]
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/defungi"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/defungi_splits.csv"))
    parser.add_argument("--out-audit", type=Path, default=Path("reports/dataset_audit.json"))
    args = parser.parse_args()

    extract_dir = download_and_extract(args.data_dir)
    audit = build_group_aware_splits(extract_dir, args.out_csv)
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
