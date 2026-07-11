"""
Model-Based Collaborative Filtering using SVD (Singular Value Decomposition)

This module implements the mathematical core of the recommendation engine.
SVD decomposes the user-item rating matrix into latent factor matrices,
discovering hidden patterns in user preferences and item characteristics.

Mathematical Foundation:
    R ≈ U × Σ × V^T
    
    Where:
        R   = User-Item rating matrix (m × n)
        U   = User-factor matrix (m × k) — encodes user preferences
        Σ   = Diagonal matrix of singular values (k × k) — factor importance  
        V^T = Item-factor matrix (k × n) — encodes item characteristics
        k   = Number of latent factors (hyperparameter)
    
    The predicted rating for user u and item i is:
        r_hat(u, i) = U[u] · Σ · V^T[:, i]
    
    This captures latent factors like "tendency to like action movies" or
    "preference for premium electronics" without explicitly defining them.
"""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from scipy import sparse
import joblib
import os

from src.utils import logger, timer, get_top_n


class SVDRecommender:
    """
    From-scratch SVD implementation using scipy.
    
    This implementation demonstrates the core linear algebra:
    1. Mean-center the ratings (remove user bias)
    2. Decompose with truncated SVD
    3. Reconstruct to get predicted ratings
    
    Parameters
    ----------
    n_factors : int
        Number of latent factors (k). Higher = more expressive but
        more prone to overfitting. Typical range: 10-200.
    """
    
    def __init__(self, n_factors=50):
        self.n_factors = n_factors
        self.user_factors = None       # U matrix
        self.singular_values = None    # Σ (diagonal values)
        self.item_factors = None       # V^T matrix
        self.user_means = None         # Per-user mean ratings
        self.global_mean = None
        self.predictions_matrix = None
    
    @timer
    def fit(self, ratings_matrix):
        """
        Fit the SVD model by decomposing the user-item matrix.
        
        Steps:
        1. Convert sparse matrix to dense
        2. Compute per-user mean ratings (for bias correction)
        3. Mean-center the matrix (subtract user means)
        4. Apply truncated SVD: R_centered ≈ U × Σ × V^T
        5. Reconstruct: R_predicted = U × Σ × V^T + user_means
        
        Parameters
        ----------
        ratings_matrix : scipy.sparse.csr_matrix
            Sparse user-item rating matrix.
        """
        logger.info(f"Fitting SVD with {self.n_factors} latent factors...")
        
        R = ratings_matrix.toarray().astype(np.float64)
        
        # Step 1: Compute user means (only from rated items)
        row_sums = np.array(ratings_matrix.sum(axis=1)).flatten()
        row_counts = np.array((ratings_matrix != 0).sum(axis=1)).flatten()
        row_counts[row_counts == 0] = 1
        self.user_means = row_sums / row_counts
        self.global_mean = ratings_matrix.data.mean() if ratings_matrix.nnz > 0 else 3.0
        
        # Step 2: Mean-center the matrix
        # Only center non-zero entries (zero = missing, not "rated 0")
        R_centered = R.copy()
        for i in range(R.shape[0]):
            nonzero_mask = R[i] != 0
            R_centered[i, nonzero_mask] -= self.user_means[i]
        
        # Step 3: Truncated SVD decomposition
        # k must be < min(m, n) - 1
        k = min(self.n_factors, min(R.shape) - 1)
        U, sigma, Vt = svds(sparse.csr_matrix(R_centered), k=k)
        
        # Store the factors
        self.user_factors = U           # (m × k)
        self.singular_values = sigma    # (k,)
        self.item_factors = Vt          # (k × n)
        
        # Step 4: Reconstruct predicted ratings
        sigma_diag = np.diag(sigma)
        self.predictions_matrix = U @ sigma_diag @ Vt
        
        # Step 5: Add back user means
        self.predictions_matrix += self.user_means[:, np.newaxis]
        
        # Clip to valid rating range
        self.predictions_matrix = np.clip(self.predictions_matrix, 1.0, 5.0)
        
        logger.info(
            f"SVD decomposition complete. "
            f"U: {U.shape}, Σ: {sigma.shape}, V^T: {Vt.shape}"
        )
    
    def predict(self, user_idx, item_idx):
        """
        Predict the rating for a specific user-item pair.
        
        Parameters
        ----------
        user_idx : int
            User index in the matrix.
        item_idx : int
            Item index in the matrix.
        
        Returns
        -------
        float
            Predicted rating clipped to [1.0, 5.0].
        """
        if self.predictions_matrix is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        return float(self.predictions_matrix[user_idx, item_idx])
    
    def recommend(self, user_idx, n=10, exclude_rated=True, rated_items=None):
        """
        Generate top-N recommendations for a user.
        
        Parameters
        ----------
        user_idx : int
            Target user index.
        n : int
            Number of recommendations.
        exclude_rated : bool
            Whether to exclude already-rated items.
        rated_items : set or None
            Set of item indices the user has already rated.
            Required if exclude_rated is True.
        
        Returns
        -------
        list of tuple
            List of (item_idx, predicted_rating) tuples.
        """
        if self.predictions_matrix is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        user_preds = self.predictions_matrix[user_idx].copy()
        
        if exclude_rated and rated_items:
            for item_idx in rated_items:
                user_preds[item_idx] = -np.inf
        
        top_indices = np.argsort(user_preds)[::-1][:n]
        
        return [(int(idx), float(user_preds[idx])) for idx in top_indices]
    
    def get_latent_factors(self, user_idx=None, item_idx=None):
        """
        Retrieve the latent factor representation for a user or item.
        
        Useful for visualization and understanding what the model learned.
        
        Parameters
        ----------
        user_idx : int, optional
            User index to retrieve factors for.
        item_idx : int, optional
            Item index to retrieve factors for.
        
        Returns
        -------
        np.ndarray
            Latent factor vector of length n_factors.
        """
        if user_idx is not None:
            return self.user_factors[user_idx] * self.singular_values
        elif item_idx is not None:
            return self.item_factors[:, item_idx] * self.singular_values
        else:
            raise ValueError("Provide either user_idx or item_idx")
    
    def save(self, path="models/svd_model.joblib"):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model_data = {
            "n_factors": self.n_factors,
            "user_factors": self.user_factors,
            "singular_values": self.singular_values,
            "item_factors": self.item_factors,
            "user_means": self.user_means,
            "global_mean": self.global_mean,
            "predictions_matrix": self.predictions_matrix,
        }
        joblib.dump(model_data, path)
        logger.info(f"SVD model saved to {path}")
    
    def load(self, path="models/svd_model.joblib"):
        """Load a trained model from disk."""
        model_data = joblib.load(path)
        self.n_factors = model_data["n_factors"]
        self.user_factors = model_data["user_factors"]
        self.singular_values = model_data["singular_values"]
        self.item_factors = model_data["item_factors"]
        self.user_means = model_data["user_means"]
        self.global_mean = model_data["global_mean"]
        self.predictions_matrix = model_data["predictions_matrix"]
        logger.info(f"SVD model loaded from {path}")




