"""
Utility functions shared across the recommendation engine modules.
"""

import numpy as np
import logging
import time
from functools import wraps

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger("recsys")


def timer(func):
    """Decorator to measure and log function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"{func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def compute_sparsity(matrix):
    """
    Compute the sparsity of a user-item matrix.
    
    Sparsity = 1 - (number of non-zero entries / total entries)
    
    A sparsity of 0.995 means 99.5% of the matrix is empty,
    which is typical for e-commerce recommendation data.
    
    Parameters
    ----------
    matrix : np.ndarray or scipy.sparse matrix
        The user-item interaction matrix.
    
    Returns
    -------
    float
        Sparsity value between 0 and 1.
    """
    from scipy import sparse

    if sparse.issparse(matrix):
        nnz = matrix.nnz
        total = matrix.shape[0] * matrix.shape[1]
    else:
        nnz = np.count_nonzero(matrix)
        total = matrix.size

    return 1.0 - (nnz / total)


def get_top_n(predictions, n=10):
    """
    Convert a list of Surprise prediction objects into top-N
    recommendations per user.
    
    Parameters
    ----------
    predictions : list of surprise.prediction_algorithms.predictions.Prediction
        Predictions from a Surprise algorithm's test() method.
    n : int
        Number of top recommendations per user.
    
    Returns
    -------
    dict
        Mapping from user_id -> list of (item_id, predicted_rating) tuples,
        sorted by predicted rating descending.
    """
    from collections import defaultdict

    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, est))

    # Sort by estimated rating descending and keep top N
    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_n[uid] = user_ratings[:n]

    return dict(top_n)


def normalize_ratings(ratings, method="mean_centering"):
    """
    Normalize a ratings array to handle user bias.
    
    Parameters
    ----------
    ratings : np.ndarray
        1D array of ratings.
    method : str
        'mean_centering' subtracts the mean rating.
        'min_max' scales to [0, 1].
    
    Returns
    -------
    np.ndarray
        Normalized ratings.
    float
        The offset/scale factor used (for de-normalization).
    """
    if method == "mean_centering":
        mask = ratings != 0
        if mask.sum() == 0:
            return ratings, 0.0
        mean_val = ratings[mask].mean()
        normalized = ratings.copy().astype(float)
        normalized[mask] -= mean_val
        return normalized, mean_val
    elif method == "min_max":
        mask = ratings != 0
        if mask.sum() == 0:
            return ratings, (0.0, 1.0)
        min_val = ratings[mask].min()
        max_val = ratings[mask].max()
        range_val = max_val - min_val if max_val != min_val else 1.0
        normalized = ratings.copy().astype(float)
        normalized[mask] = (normalized[mask] - min_val) / range_val
        return normalized, (min_val, range_val)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


