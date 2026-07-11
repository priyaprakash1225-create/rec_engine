"""
Evaluation Framework for Recommendation Models

Implements both rating-prediction metrics (RMSE, MAE) and
ranking-based metrics (Precision@K, Recall@K, NDCG@K, Coverage).

Rating metrics measure how well we predict the exact rating.
Ranking metrics measure how well we order items — which is what
actually matters in production (users see a ranked list, not numbers).
"""

import numpy as np
from collections import defaultdict
from src.utils import logger


# ---------------------------------------------------------------------------
# Rating Prediction Metrics
# ---------------------------------------------------------------------------

def rmse(y_true, y_pred):
    """
    Root Mean Squared Error.
    
    RMSE = sqrt( (1/n) × Σ(y_true - y_pred)² )
    
    Lower is better. Penalizes large errors more than MAE.
    Typical good values for 1-5 rating scale: 0.85 - 1.0
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    """
    Mean Absolute Error.
    
    MAE = (1/n) × Σ|y_true - y_pred|
    
    Lower is better. More interpretable than RMSE — represents
    average rating prediction error in the same units.
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


# ---------------------------------------------------------------------------
# Ranking Metrics (these matter more in production)
# ---------------------------------------------------------------------------

def precision_at_k(recommended_items, relevant_items, k=10):
    """
    Precision@K: Of the top-K recommended items, how many are relevant?
    
    Precision@K = |recommended ∩ relevant| / K
    
    Parameters
    ----------
    recommended_items : list
        Ordered list of recommended item IDs.
    relevant_items : set
        Set of truly relevant item IDs (e.g., items the user actually rated ≥ 4).
    k : int
        Number of top recommendations to evaluate.
    
    Returns
    -------
    float
        Precision value between 0 and 1.
    """
    top_k = recommended_items[:k]
    n_relevant = len(set(top_k) & set(relevant_items))
    return n_relevant / k if k > 0 else 0.0


def recall_at_k(recommended_items, relevant_items, k=10):
    """
    Recall@K: Of all relevant items, how many appear in the top-K?
    
    Recall@K = |recommended ∩ relevant| / |relevant|
    
    Parameters
    ----------
    recommended_items : list
        Ordered list of recommended item IDs.
    relevant_items : set
        Set of truly relevant item IDs.
    k : int
        Number of top recommendations to evaluate.
    
    Returns
    -------
    float
        Recall value between 0 and 1.
    """
    if not relevant_items:
        return 0.0
    top_k = recommended_items[:k]
    n_relevant = len(set(top_k) & set(relevant_items))
    return n_relevant / len(relevant_items)


def ndcg_at_k(recommended_items, relevant_items, k=10):
    """
    Normalized Discounted Cumulative Gain at K.
    
    NDCG measures not just whether relevant items appear in the top-K,
    but whether they appear at the TOP of the top-K. Items ranked higher
    get more credit.
    
    DCG@K = Σ(i=1 to K) rel(i) / log2(i + 1)
    NDCG@K = DCG@K / IDCG@K
    
    Where IDCG is the DCG of the perfect ranking (all relevant items first).
    
    Parameters
    ----------
    recommended_items : list
        Ordered list of recommended item IDs.
    relevant_items : set
        Set of truly relevant item IDs.
    k : int
        Number of top recommendations to evaluate.
    
    Returns
    -------
    float
        NDCG value between 0 and 1. Higher is better.
    """
    top_k = recommended_items[:k]
    
    # DCG: relevance(i) / log2(i + 1)
    dcg = 0.0
    for i, item in enumerate(top_k):
        rel = 1.0 if item in relevant_items else 0.0
        dcg += rel / np.log2(i + 2)  # +2 because i is 0-indexed
    
    # IDCG: perfect ranking
    n_relevant_in_k = min(len(relevant_items), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_relevant_in_k))
    
    return dcg / idcg if idcg > 0 else 0.0


def coverage(all_recommendations, total_items):
    """
    Coverage: What fraction of all items ever get recommended?
    
    Coverage = |unique recommended items| / |total items|
    
    Low coverage means the system only recommends popular items
    (popularity bias). Higher is better for diversity.
    
    Parameters
    ----------
    all_recommendations : list of list
        List of recommendation lists (one per user).
    total_items : int
        Total number of items in the catalog.
    
    Returns
    -------
    float
        Coverage value between 0 and 1.
    """
    unique_recommended = set()
    for recs in all_recommendations:
        unique_recommended.update(recs)
    
    return len(unique_recommended) / total_items if total_items > 0 else 0.0


# ---------------------------------------------------------------------------
# Model Evaluation Pipeline
# ---------------------------------------------------------------------------

def evaluate_model(
    model_name,
    predict_fn,
    recommend_fn,
    test_df,
    all_item_ids,
    k=10,
    relevance_threshold=4.0,
    max_users=200,
):
    """
    Comprehensive evaluation of a recommendation model.
    
    Computes both rating-prediction and ranking metrics.
    
    Parameters
    ----------
    model_name : str
        Name of the model (for logging).
    predict_fn : callable
        Function(user_id, item_id) -> predicted_rating.
    recommend_fn : callable
        Function(user_id) -> list of (item_id, score) tuples.
    test_df : pd.DataFrame
        Test set with columns [userId, productId, Rating].
    all_item_ids : list
        All item IDs in the catalog.
    k : int
        K value for ranking metrics.
    relevance_threshold : float
        Minimum rating to consider an item "relevant" for ranking metrics.
    max_users : int
        Maximum number of users to evaluate (for speed).
    
    Returns
    -------
    dict
        Dictionary of metric_name -> metric_value.
    """
    logger.info(f"Evaluating model: {model_name}...")
    
    # --- Rating prediction metrics ---
    y_true = []
    y_pred = []
    
    for _, row in test_df.iterrows():
        try:
            pred = predict_fn(row["userId"], row["productId"])
            y_true.append(row["Rating"])
            y_pred.append(pred)
        except Exception:
            continue
    
    rating_rmse = rmse(y_true, y_pred) if y_true else float("inf")
    rating_mae = mae(y_true, y_pred) if y_true else float("inf")
    
    # --- Ranking metrics ---
    test_users = test_df["userId"].unique()
    if len(test_users) > max_users:
        rng = np.random.RandomState(42)
        test_users = rng.choice(test_users, size=max_users, replace=False)
    
    precisions = []
    recalls = []
    ndcgs = []
    all_recs = []
    
    for user_id in test_users:
        # Get relevant items (items the user rated >= threshold in the test set)
        user_test = test_df[test_df["userId"] == user_id]
        relevant = set(
            user_test[user_test["Rating"] >= relevance_threshold]["productId"]
        )
        
        if not relevant:
            continue
        
        # Get recommendations
        try:
            recs = recommend_fn(user_id)
            rec_items = [r[0] if isinstance(r, tuple) else r.get("item_id", r) for r in recs]
        except Exception:
            continue
        
        all_recs.append(rec_items)
        precisions.append(precision_at_k(rec_items, relevant, k))
        recalls.append(recall_at_k(rec_items, relevant, k))
        ndcgs.append(ndcg_at_k(rec_items, relevant, k))
    
    cov = coverage(all_recs, len(all_item_ids)) if all_recs else 0.0
    
    results = {
        "model": model_name,
        "RMSE": round(rating_rmse, 4),
        "MAE": round(rating_mae, 4),
        f"Precision@{k}": round(np.mean(precisions), 4) if precisions else 0.0,
        f"Recall@{k}": round(np.mean(recalls), 4) if recalls else 0.0,
        f"NDCG@{k}": round(np.mean(ndcgs), 4) if ndcgs else 0.0,
        "Coverage": round(cov, 4),
        "n_predictions": len(y_true),
        "n_users_evaluated": len(precisions),
    }
    
    logger.info(f"Results for {model_name}: {results}")
    return results


def compare_models(results_list):
    """
    Create a comparison table from multiple model evaluation results.
    
    Parameters
    ----------
    results_list : list of dict
        List of result dicts from evaluate_model().
    
    Returns
    -------
    pd.DataFrame
        Comparison table with models as rows and metrics as columns.
    """
    import pandas as pd
    
    df = pd.DataFrame(results_list)
    df = df.set_index("model")
    
    logger.info(f"\n=== Model Comparison ===\n{df.to_string()}\n")
    return df


