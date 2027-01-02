"""Shared preparation and cross-validation for the ASL study."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline

from app.features import extract_features, feature_names

ROOT = Path(__file__).resolve().parents[1]
FEATURES = feature_names()
STATIC = "ABCDEFGHIKLMNOPQRSTUVWXY"
SEED = 42


def read_csv(path):
    df = pd.read_csv(path, float_precision="round_trip")
    if set(df.columns) != set(FEATURES + ["label"]):
        raise ValueError("Expected 21 named x/y/z triples and label. Inspect the schema.")
    df = df[FEATURES + ["label"]].copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="raise")
    if df.empty or df.isna().any().any() or not np.isfinite(df[FEATURES]).all().all():
        raise ValueError("Empty, missing or non-finite data. Inspect the source before training.")
    df["label"] = df.label.astype(str).str.strip()
    if df.label.eq("").any():
        raise ValueError("Blank label")
    return df


def duplicate_log(df):
    repeated = df.duplicated(FEATURES, keep=False)
    log = df.loc[repeated, ["label"]].copy()
    log["source_row"] = log.index + 1
    log["first_row"] = df.loc[repeated].groupby(FEATURES)["label"].transform(
        lambda labels: labels.index.min() + 1
    ) if repeated.any() else pd.Series(dtype=int)
    log["row_gap"] = log.source_row - log.first_row
    log["extra_copy"] = df.duplicated().loc[repeated]
    return log


def prepare(df, raw=False, static_only=False):
    clean = df[df.label.isin(list(STATIC))].copy() if static_only else df.copy()
    if clean.empty:
        raise ValueError("No samples in scope.")
    if raw:
        points = clean[FEATURES].to_numpy(float).reshape(-1, 21, 3)
        vectors = [extract_features(hand) for hand in points]
        if any(v is None for v in vectors):
            raise ValueError("Degenerate hand. Check wrist to middle fingertip distance.")
        clean[FEATURES] = np.stack(vectors)
    else:
        wrist = clean[FEATURES[:3]].to_numpy()
        lengths = np.linalg.norm(clean[["x12", "y12", "z12"]], axis=1)
        if np.any(wrist != 0) or not np.allclose(lengths, 1, atol=1e-5):
            raise ValueError("Expected project-normalized data. Use --raw for MediaPipe coordinates.")
    clean = clean.drop_duplicates()
    if clean.duplicated(FEATURES).any():
        raise ValueError("Identical normalized features have conflicting labels. Review source rows.")
    return clean


def original_overlap(df):
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.label)
    seen = pd.MultiIndex.from_frame(train[FEATURES])
    overlap = pd.MultiIndex.from_frame(test[FEATURES]).isin(seen)
    return int(overlap.sum()), len(test)


def pose_groups(X, radius=0.02):
    tree = cKDTree(X[:, 3:])
    graph = tree.sparse_distance_matrix(tree, radius * np.sqrt(60), output_type="coo_matrix")
    return connected_components(graph, directed=False)[1]


def forest():
    return make_pipeline(VarianceThreshold(), RandomForestClassifier(
        n_estimators=100, random_state=SEED, n_jobs=1
    ))


def scores(y, pred):
    return dict(accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro", zero_division=0))


def evaluate(clean, radius=0.02, folds=5, grouped_only=False):
    X = clean[FEATURES].to_numpy(float)
    y = clean.label.to_numpy()
    groups = pose_groups(X, radius)
    if clean.label.nunique() < 2 or clean.label.value_counts().min() < folds:
        raise ValueError("Need two or more classes with at least one row per fold each.")
    splitters = {
        "random": StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y),
        "grouped": StratifiedGroupKFold(folds, shuffle=True, random_state=SEED).split(X, y, groups)
    }
    if grouped_only:
        del splitters["random"]
    out = pd.DataFrame({"source_row": clean.index + 1, "label": y, "group": groups})
    metrics = []
    for method, splits in splitters.items():
        for fold, (train, test) in enumerate(splits, 1):
            if set(y[train]) != set(y):
                raise ValueError("Training fold lacks a class. Collect more independent poses.")
            overlap = np.isin(groups[test], groups[train])
            if method == "grouped" and overlap.any():
                raise RuntimeError("Group leakage")
            model = forest().fit(X[train], y[train])
            proba = model.predict_proba(X[test])
            pred = model.classes_[proba.argmax(axis=1)]
            out.loc[test, method + "_fold"] = fold
            out.loc[test, method + "_prediction"] = pred
            out.loc[test, method + "_confidence"] = proba.max(axis=1)
            out.loc[test, method + "_shared"] = overlap
            if method == "grouped":
                out.loc[test, "majority"] = pd.Series(y[train]).mode().iloc[0]
            metrics.append(dict(method=method, fold=fold, n=len(test),
                                classes=len(set(y[test])), shared=int(overlap.sum()),
                                accuracy=accuracy_score(y[test], pred)))
    if out.isna().any().any():
        raise RuntimeError("Missing out-of-fold predictions")
    summary = {key: scores(y, out[col]) for key, col in [
        ("majority", "majority"), ("random", "random_prediction"),
        ("grouped", "grouped_prediction")] if col in out}
    return out, pd.DataFrame(metrics), pd.DataFrame(summary).T
