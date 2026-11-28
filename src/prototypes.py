import numpy as np


def build_class_prototypes(samples, threshold):
    prototypes, _ = fit_class_prototypes(samples, threshold)
    return prototypes


def fit_class_prototypes(samples, threshold):
    """Return vectors and statistics for the samples assigned during fitting."""
    prototypes = []
    assignments = []
    for sample in samples:
        distances = [np.linalg.norm(sample - prototype) for prototype in prototypes]
        if not distances or min(distances) > threshold:
            prototypes.append(sample.copy())
            assignments.append([sample])
        else:
            nearest = int(np.argmin(distances))
            prototypes[nearest] = 0.9 * prototypes[nearest] + 0.1 * sample
            assignments[nearest].append(sample)

    statistics = []
    for prototype, members in zip(prototypes, assignments):
        distances = np.linalg.norm(np.asarray(members) - prototype, axis=1)
        statistics.append({
            "support_count": len(members),
            "mean_distance": float(distances.mean()),
            "max_distance": float(distances.max()),
        })

    return prototypes, statistics


def predict_with_prototypes(samples, prototypes):
    labels = np.repeat(
        list(prototypes), [len(vectors) for vectors in prototypes.values()]
    )
    vectors = np.concatenate(list(prototypes.values()), axis=0)
    distances = np.linalg.norm(samples[:, None, :] - vectors[None, :, :], axis=2)
    return labels[distances.argmin(axis=1)]
