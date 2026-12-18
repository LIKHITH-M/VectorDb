"""
similarity.py - Manual cosine similarity calculations with NumPy.

ChromaDB computes cosine distance automatically under the hood. This module
lets you see and verify the exact linear algebra behind similarity search:

    cosine_similarity(A, B) = (A · B) / (||A|| * ||B||)
    cosine_distance(A, B)   = 1 - cosine_similarity(A, B)

IMPORTANT: Cosine similarity measures the angle between two vectors (ranging
from -1 to 1). It is NOT a confidence score or probability percentage!
"""

import numpy as np


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Manually calculate cosine similarity between two equal-length vectors."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Both inputs must be 1D vectors.")
    if a.shape != b.shape:
        raise ValueError(
            f"Vector dimension mismatch: {a.shape[0]} vs {b.shape[0]}. "
            "Make sure both vectors come from the same embedding model and dimension setting."
        )

    dot_product = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # Clip tiny floating-point rounding drift (e.g., 1.0000000000000002 -> 1.0).
    return float(np.clip(dot_product / (norm_a * norm_b), -1.0, 1.0))


def explain_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> dict:
    """Return all intermediate values used in cosine similarity for learning.

    Useful in the UI so you can trace every step: dot product, vector lengths
    (L2 norms), angle in degrees, cosine similarity, and cosine distance.
    """
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)

    if a.shape != b.shape:
        raise ValueError(
            f"Vector dimension mismatch: {a.shape[0]} vs {b.shape[0]}."
        )

    dot_product = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))

    if norm_a == 0.0 or norm_b == 0.0:
        similarity = 0.0
    else:
        similarity = float(np.clip(dot_product / (norm_a * norm_b), -1.0, 1.0))

    distance = 1.0 - similarity
    angle_degrees = float(np.degrees(np.arccos(similarity)))

    return {
        "dimensions": int(a.shape[0]),
        "dot_product": dot_product,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "cosine_similarity": similarity,
        "cosine_distance": distance,
        "angle_degrees": angle_degrees,
        "elementwise_products_preview": [float(x) for x in (a[:10] * b[:10])],
    }


def distance_to_similarity(cosine_distance: float) -> float:
    """Convert ChromaDB's cosine distance back into cosine similarity.

    ChromaDB defines cosine distance as:  d = 1 - cos(theta)
    So rearranging gives:                 cos(theta) = 1 - d
    """
    return float(1.0 - cosine_distance)
