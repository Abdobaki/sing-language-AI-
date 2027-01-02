import math
import numpy as np


def extract_features(landmarks):
    """Convert 21 raw (x, y, z) landmarks into a normalized 63-element feature vector.

    Normalization pipeline:
        1. Subtract wrist (landmark 0) so all points are relative to it.
        2. Compute hand size = distance(wrist, middle-finger-tip[landmark 12]).
        3. Divide all coordinates by hand size for scale invariance.
        4. Flatten to a 1-D array of 63 values.

    Args:
        landmarks: list of 21 (x, y, z) tuples (normalized MediaPipe coords).

    Returns:
        numpy array of shape (63,), or None if hand size is too small.
    """
    points = np.array(landmarks, dtype=np.float64)  # shape (21, 3)

    if points.shape != (21, 3) or not np.isfinite(points).all():
        return None

    # Step 1: Center on wrist
    wrist = points[0].copy()
    points -= wrist

    # Step 2: Compute hand scale (wrist → middle finger tip)
    hand_size = np.linalg.norm(points[12])
    if hand_size < 1e-6:
        return None  # Degenerate detection

    # Step 3: Scale-normalize
    points /= hand_size

    # Step 4: Flatten to 63 features
    return points.flatten()


def feature_names():
    """Return column names for the 63 features (useful for CSV headers)."""
    names = []
    for i in range(21):
        names.extend([f"x{i}", f"y{i}", f"z{i}"])
    return names
