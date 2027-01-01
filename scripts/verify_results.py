"""Check public study outputs without fitting another classifier."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analysis import ROOT, FEATURES, prepare, read_csv, pose_groups, scores
from scripts.download_dataset import RAW, verify


def main():
    verify()
    results = ROOT / "results"
    clean = prepare(read_csv(RAW), raw=True, static_only=True)
    saved = read_csv(ROOT / "dataset" / "static_clean.csv")
    pd.testing.assert_frame_equal(clean.reset_index(drop=True), saved)
    out = pd.read_csv(results / "predictions.csv")
    assert len(out) == 1846 and out.source_row.is_unique
    np.testing.assert_array_equal(out.source_row, clean.index + 1)
    np.testing.assert_array_equal(out.label, clean.label)
    np.testing.assert_array_equal(out.group, pose_groups(clean[FEATURES].to_numpy()))
    assert out.groupby("group").grouped_fold.nunique().max() == 1
    assert out.grouped_shared.sum() == 0 and out.random_shared.sum() == 466
    assert out.grouped_fold.nunique() == out.random_fold.nunique() == 5
    metrics = pd.read_csv(results / "metrics.csv", index_col=0)
    for key in ["random", "grouped", "majority"]:
        pred = out["majority" if key == "majority" else key + "_prediction"]
        actual = pd.Series(scores(out.label, pred))
        np.testing.assert_allclose(metrics.loc[key], actual)
    matrix = pd.read_csv(results / "confusion.csv", index_col=0)
    np.testing.assert_array_equal(matrix, pd.crosstab(out.label, out.grouped_prediction))
    assert matrix.at["V", "U"] == 46 and matrix.at["U", "V"] == 29
    assert len(pd.read_csv(results / "correlations.csv")) == 1770
    assert len(list((ROOT / "figures").glob("*.png"))) == 7
    print("Verified public data, fold separation, predictions, scores and outputs.")


if __name__ == "__main__":
    main()
