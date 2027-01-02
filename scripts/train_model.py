"""Evaluate the Random Forest before fitting a separate deployment model."""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.metrics import classification_report

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analysis import (ROOT, FEATURES, duplicate_log, evaluate, forest,
                              original_overlap, prepare, read_csv)
from scripts.download_dataset import RAW, verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--raw", action="store_true", help="Normalize raw MediaPipe coordinates")
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "sign_model.pkl")
    args = parser.parse_args()
    if args.csv and args.public:
        parser.error("Choose either --public or --csv")
    local = ROOT / "data" / "landmarks.csv"
    source = args.csv or (RAW if args.public or not local.exists() else local)
    public = source.resolve() == RAW.resolve()
    if public:
        verify()
    df = read_csv(source)
    print(f"Source {source}, rows {len(df)}, classes {df.label.nunique()}")
    print("Constant features", df[FEATURES].columns[df[FEATURES].nunique() == 1].tolist())
    print("Extra copies by label", df[df.duplicated()].label.value_counts().to_dict())
    output = ROOT / "data" / ("public_audit" if public else "local_audit")
    output.mkdir(parents=True, exist_ok=True)
    duplicate_log(df).to_csv(output / "duplicate_rows.csv", index=False)
    if df.label.value_counts().min() >= 2 and np.ceil(len(df) * 0.2) >= df.label.nunique():
        print("Original split, exact overlap and test size", original_overlap(df))
    clean = prepare(df, raw=public or args.raw, static_only=public or args.static_only)
    clean.to_csv(output / "cleaned.csv", index=False)
    print(f"Prepared {len(clean)} samples")
    out, folds, summary = evaluate(clean)
    out.to_csv(output / "predictions.csv", index=False)
    print(folds.to_string(index=False))
    print(summary)
    print(classification_report(out.label, out.grouped_prediction, zero_division=0))
    if not args.evaluate_only:
        model = forest().fit(clean[FEATURES].to_numpy(), clean.label)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.model, compress=3)
        print(f"Deployment model saved to {args.model}")


if __name__ == "__main__":
    main()
