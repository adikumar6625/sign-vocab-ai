import numpy as np
import pandas as pd

LANDMARK_COLUMNS = [f"{axis}{index}" for index in range(21) for axis in "xyz"]
PROTOTYPE_THRESHOLD = 1.45
UNKNOWN_DISTANCE = 2.0


def normalize_landmarks(samples):
    """Center on the wrist and scale by the wrist-to-middle-finger-base distance."""
    features = np.asarray(samples, dtype=float)
    points = features.reshape(*features.shape[:-1], 21, 3)
    centered = points - points[..., :1, :]
    palm_size = np.linalg.norm(centered[..., 9, :], axis=-1)
    if not np.isfinite(centered).all() or np.any(palm_size <= 1e-6):
        raise ValueError("Landmarks must be finite and have a nonzero palm size.")
    return (centered / palm_size[..., None, None]).reshape(features.shape)


def load_landmarks(path):
    data = pd.read_csv(path, skipinitialspace=True)
    features = normalize_landmarks(data[LANDMARK_COLUMNS].to_numpy(dtype=float))
    return pd.DataFrame(features, columns=LANDMARK_COLUMNS), data["label"]
