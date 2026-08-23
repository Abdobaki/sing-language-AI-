"""Download and prepare the ASL landmark dataset from Kaggle.

Usage:
    python scripts/download_dataset.py

Downloads the ASL Gesture Dataset (MediaPipe landmarks) from Kaggle,
converts it to our expected CSV format, and saves to data/landmarks.csv.

NOTE: First time running, you may need to authenticate with Kaggle.
      The script will guide you through the process.
"""

import os
import sys
import shutil

def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    output_csv = os.path.join(data_dir, "landmarks.csv")
    os.makedirs(data_dir, exist_ok=True)

    # --- Download from Kaggle ---
    try:
        import kagglehub
    except ImportError:
        print("ERROR: kagglehub not installed. Run:")
        print("  pip install kagglehub")
        sys.exit(1)

    print("Downloading ASL Gesture Dataset from Kaggle...")
    print("(If prompted, follow the authentication instructions)\n")

    try:
        path = kagglehub.dataset_download("gksv12/asl-gesture-dataset-using-media-pipe")
        print(f"Dataset downloaded to: {path}")
    except Exception as e:
        print(f"ERROR downloading dataset: {e}")
        print("\nAlternative: Download manually from:")
        print("  https://www.kaggle.com/datasets/gksv12/asl-gesture-dataset-using-media-pipe")
        print(f"  Then place the CSV file in: {data_dir}")
        sys.exit(1)

    # --- Find the CSV file in the downloaded dataset ---
    import pandas as pd

    csv_file = None
    for root, dirs, files in os.walk(path):
        for f in files:
            if f.endswith(".csv"):
                csv_file = os.path.join(root, f)
                break
        if csv_file:
            break

    if csv_file is None:
        print(f"ERROR: No CSV file found in {path}")
        sys.exit(1)

    print(f"Found CSV: {csv_file}")

    # --- Load and inspect ---
    df = pd.read_csv(csv_file)
    print(f"\nOriginal dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns[:6])} ... {list(df.columns[-3:])}")

    # --- Convert to our format ---
    # The Kaggle dataset may have columns like: landmark_0_x, landmark_0_y, ...
    # Or columns like: x0, y0, z0, ..., label
    # We need: x0, y0, z0, x1, y1, z1, ..., x20, y20, z20, label

    # Detect the label column
    label_col = None
    for candidate in ["label", "Label", "class", "Class", "sign", "Sign", "gesture"]:
        if candidate in df.columns:
            label_col = candidate
            break

    if label_col is None:
        # Try the last column
        label_col = df.columns[-1]
        print(f"Assuming last column '{label_col}' is the label column")

    # Get feature columns (everything except label)
    feature_cols = [c for c in df.columns if c != label_col]

    if len(feature_cols) != 63:
        print(f"\nWARNING: Expected 63 feature columns, got {len(feature_cols)}")
        print("The dataset format may not be compatible.")
        if len(feature_cols) < 63:
            print("Too few features. Cannot proceed.")
            sys.exit(1)
        else:
            print(f"Taking first 63 feature columns...")
            feature_cols = feature_cols[:63]

    # Build our standard column names
    our_columns = []
    for i in range(21):
        our_columns.extend([f"x{i}", f"y{i}", f"z{i}"])
    our_columns.append("label")

    # Create new dataframe with our column names
    new_df = df[feature_cols].copy()
    new_df.columns = our_columns[:-1]  # 63 feature columns
    new_df["label"] = df[label_col].values

    # Filter to just the letters we want for Phase 1 (or keep all)
    available_labels = sorted(new_df["label"].unique())
    print(f"\nAvailable labels: {available_labels}")

    # Save full dataset
    new_df.to_csv(output_csv, index=False)
    print(f"\nDataset saved to: {output_csv}")
    print(f"Total samples: {len(new_df)}")
    print(f"\nSamples per label:")
    print(new_df["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
