"""Training script.

Usage:
    python scripts/train_model.py

Reads data/landmarks.csv, trains a Random Forest classifier,
prints accuracy metrics, and saves the model to models/sign_model.pkl.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(project_root, "data", "landmarks.csv")
    model_dir = os.path.join(project_root, "models")
    model_path = os.path.join(model_dir, "sign_model.pkl")

    # --- Load dataset ---
    if not os.path.exists(csv_path):
        print(f"ERROR: Dataset not found at {csv_path}")
        print("Run scripts/collect_data.py first, or place your CSV there.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"Dataset loaded: {len(df)} samples")
    print(f"Labels found: {sorted(df['label'].unique())}")
    print(f"Samples per label:")
    print(df['label'].value_counts().to_string())
    print()

    # --- Split features and labels ---
    X = df.drop("label", axis=1).values
    y = df["label"].values

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples:     {len(X_test)}")
    print()

    # --- Train Random Forest ---
    print("Training Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,  # Use all CPU cores
    )
    model.fit(X_train, y_train)

    # --- Evaluate ---
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  ACCURACY: {accuracy * 100:.1f}%")
    print(f"{'='*50}\n")

    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    labels = sorted(df['label'].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    # Pretty print
    header = "     " + "  ".join(f"{l:>4}" for l in labels)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>4}" for v in row)
        print(f"{labels[i]:>4} [{row_str}]")

    # --- Save model ---
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()
