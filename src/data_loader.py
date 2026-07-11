"""
Data loading, preprocessing, and train/test splitting for the 
Amazon Electronics recommendation engine.

Supports loading real Amazon review data or generating synthetic
data for development and testing.
"""

import os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
from src.utils import logger, timer, compute_sparsity


# ---------------------------------------------------------------------------
# Synthetic data generation (for development without the real dataset)
# ---------------------------------------------------------------------------

def generate_synthetic_data(
    n_users=1000,
    n_items=500,
    n_interactions=50000,
    output_path="data/ratings_Electronics.csv",
    seed=42,
):
    """
    Generate realistic synthetic e-commerce review data.
    
    Creates data with power-law distributions for user activity
    and item popularity, mimicking real e-commerce patterns where
    a few items are very popular and most users rate only a few items.
    
    Parameters
    ----------
    n_users : int
        Number of unique users.
    n_items : int  
        Number of unique items.
    n_interactions : int
        Total number of user-item interactions to generate.
    output_path : str
        Path to save the generated CSV.
    seed : int
        Random seed for reproducibility.
    
    Returns
    -------
    pd.DataFrame
        The generated ratings dataframe.
    """
    rng = np.random.RandomState(seed)
    
    # Generate user and item IDs
    user_ids = [f"U{str(i).zfill(5)}" for i in range(n_users)]
    item_ids = [f"B{str(i).zfill(6)}" for i in range(n_items)]
    
    # Power-law distribution for user activity (some users rate a lot)
    user_weights = rng.power(0.5, n_users)
    user_weights /= user_weights.sum()
    
    # Power-law distribution for item popularity (some items are very popular)
    item_weights = rng.power(0.3, n_items)
    item_weights /= item_weights.sum()
    
    # Sample interactions
    sampled_users = rng.choice(user_ids, size=n_interactions, p=user_weights)
    sampled_items = rng.choice(item_ids, size=n_interactions, p=item_weights)
    
    # Generate ratings with a slight positive skew (most e-commerce ratings are 4-5)
    ratings = rng.choice(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        size=n_interactions,
        p=[0.05, 0.08, 0.15, 0.32, 0.40],
    )
    
    # Generate timestamps spanning 2 years
    base_ts = 1577836800  # 2020-01-01
    timestamps = base_ts + rng.randint(0, 63072000, size=n_interactions)  # 2 years
    
    df = pd.DataFrame({
        "userId": sampled_users,
        "productId": sampled_items,
        "Rating": ratings,
        "timestamp": timestamps,
    })
    
    # Remove duplicate (user, item) pairs — keep the latest
    df = df.sort_values("timestamp").drop_duplicates(
        subset=["userId", "productId"], keep="last"
    )
    
    # Generate synthetic product categories for hybrid model
    categories = [
        "Headphones", "Cables", "Batteries", "Speakers",
        "Phone Accessories", "Camera", "Computer Accessories", "Storage",
        "Smart Home", "Wearables", "Audio", "Networking", "Gaming",
    ]
    item_categories = {
        iid: rng.choice(categories) for iid in item_ids
    }
    df["category"] = df["productId"].map(item_categories)
    
    # Generate realistic product descriptions with NER-extractable attributes
    # These descriptions contain colors, materials, features, and categories
    # that the NLP pipeline can extract as structured entities
    colors = ["black", "white", "silver", "blue", "red", "gray", "gold", "rose gold", "navy", "green"]
    materials = ["leather", "plastic", "aluminum", "silicone", "metal", "stainless steel", "nylon", "fabric", "carbon fiber"]
    features_list = [
        "wireless", "bluetooth", "noise-canceling", "waterproof", "rechargeable",
        "usb-c", "fast charging", "led", "touchscreen", "foldable",
        "ergonomic", "portable", "adjustable", "magnetic", "smart",
        "hd", "stereo", "lightweight", "shockproof", "rgb",
    ]
    cat_nouns = {
        "Headphones": ["headphones", "earbuds", "earphones"],
        "Cables": ["cable", "adapter", "charger"],
        "Batteries": ["battery", "power bank"],
        "Speakers": ["speaker", "speakers"],
        "Phone Accessories": ["case", "cover", "screen protector"],
        "Camera": ["camera", "lens", "tripod"],
        "Computer Accessories": ["keyboard", "mouse", "webcam", "mousepad"],
        "Storage": ["hard drive", "ssd", "flash drive", "memory card"],
        "Smart Home": ["light", "bulb", "smart home"],
        "Wearables": ["smartwatch", "fitness tracker", "watch"],
        "Audio": ["microphone", "speaker", "headphones"],
        "Networking": ["router", "extender", "modem"],
        "Gaming": ["controller", "gamepad", "mouse", "keyboard"],
    }
    brands = ["sony", "samsung", "anker", "jbl", "logitech", "bose", "belkin", "corsair", "sennheiser", "philips"]
    
    # Build per-item descriptions (one description per product, not per review)
    item_descriptions = {}
    for iid in item_ids:
        cat = item_categories[iid]
        noun = rng.choice(cat_nouns.get(cat, ["device"]))
        color = rng.choice(colors)
        material = rng.choice(materials)
        n_feats = rng.randint(1, 4)
        feats = list(rng.choice(features_list, size=n_feats, replace=False))
        brand = rng.choice(brands)
        
        desc = f"{brand} {color} {material} {noun} with {' and '.join(feats)}"
        item_descriptions[iid] = desc
    
    df["description"] = df["productId"].map(item_descriptions)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(
        f"Generated synthetic data: {len(df)} interactions, "
        f"{df['userId'].nunique()} users, {df['productId'].nunique()} items"
    )
    
    return df


# ---------------------------------------------------------------------------
# Data loading and preprocessing
# ---------------------------------------------------------------------------

@timer
def load_data(filepath="data/ratings_Electronics.csv", generate_if_missing=True):
    """
    Load the Amazon Electronics reviews dataset.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    generate_if_missing : bool
        If True and the file doesn't exist, generate synthetic data.
    
    Returns
    -------
    pd.DataFrame
        Loaded and cleaned dataframe with columns:
        [userId, productId, Rating, timestamp]
    """
    if not os.path.exists(filepath):
        if generate_if_missing:
            logger.warning(f"Dataset not found at {filepath}. Generating synthetic data...")
            return generate_synthetic_data(output_path=filepath)
        else:
            raise FileNotFoundError(
                f"Dataset not found at {filepath}. "
                f"See data/README.md for download instructions."
            )
    
    logger.info(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Standardize column names (handle different CSV formats)
    column_map = {
        "rating": "Rating",
        "score": "Rating",
        "overall": "Rating",
        "reviewerID": "userId",
        "asin": "productId",
        "user_id": "userId",
        "product_id": "productId",
        "item_id": "productId",
    }
    df.rename(columns={k: v for k, v in column_map.items() if k in df.columns}, inplace=True)
    
    required_cols = ["userId", "productId", "Rating"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}. Found: {list(df.columns)}")
    
    logger.info(f"Raw data: {len(df)} rows, {df['userId'].nunique()} users, {df['productId'].nunique()} items")
    
    return df


@timer
def filter_data(df, min_user_ratings=5, min_item_ratings=5):
    """
    Filter users and items with fewer than the minimum number of ratings.
    
    This reduces sparsity and focuses on users/items with enough
    signal for meaningful collaborative filtering.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw ratings dataframe.
    min_user_ratings : int
        Minimum number of ratings per user.
    min_item_ratings : int
        Minimum number of ratings per item.
    
    Returns
    -------
    pd.DataFrame
        Filtered dataframe.
    """
    initial_len = len(df)
    
    # Iteratively filter until stable (filtering users may orphan items and vice versa)
    for iteration in range(10):
        prev_len = len(df)
        
        user_counts = df["userId"].value_counts()
        active_users = user_counts[user_counts >= min_user_ratings].index
        df = df[df["userId"].isin(active_users)]
        
        item_counts = df["productId"].value_counts()
        popular_items = item_counts[item_counts >= min_item_ratings].index
        df = df[df["productId"].isin(popular_items)]
        
        if len(df) == prev_len:
            break
    
    logger.info(
        f"Filtered: {initial_len} -> {len(df)} interactions "
        f"({df['userId'].nunique()} users, {df['productId'].nunique()} items)"
    )
    
    return df.reset_index(drop=True)


@timer
def create_user_item_matrix(df):
    """
    Create the User-Item Rating Matrix as a sparse pivot table.
    
    This is the core data structure for collaborative filtering.
    Rows = users, Columns = items, Values = ratings.
    Missing values (no interaction) are stored as 0 in sparse format.
    
    Parameters
    ----------
    df : pd.DataFrame
        Filtered ratings dataframe.
    
    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse user-item matrix.
    dict
        Mapping from userId -> matrix row index.
    dict
        Mapping from productId -> matrix column index.
    dict
        Reverse mapping from matrix row index -> userId.
    dict
        Reverse mapping from matrix col index -> productId.
    """
    # Create mappings
    users = sorted(df["userId"].unique())
    items = sorted(df["productId"].unique())
    
    user_to_idx = {uid: i for i, uid in enumerate(users)}
    item_to_idx = {iid: i for i, iid in enumerate(items)}
    idx_to_user = {i: uid for uid, i in user_to_idx.items()}
    idx_to_item = {i: iid for iid, i in item_to_idx.items()}
    
    # Build sparse matrix
    rows = df["userId"].map(user_to_idx).values
    cols = df["productId"].map(item_to_idx).values
    ratings = df["Rating"].values.astype(np.float32)
    
    matrix = sparse.csr_matrix(
        (ratings, (rows, cols)),
        shape=(len(users), len(items)),
    )
    
    sparsity = compute_sparsity(matrix)
    logger.info(
        f"User-Item Matrix: {matrix.shape[0]} users × {matrix.shape[1]} items, "
        f"sparsity = {sparsity:.4f} ({sparsity*100:.2f}%)"
    )
    
    return matrix, user_to_idx, item_to_idx, idx_to_user, idx_to_item


@timer
def time_based_split(df, test_ratio=0.2):
    """
    Split data by timestamp — train on past, test on future.
    
    This is more realistic than random splitting because it
    simulates the real-world scenario where we predict future
    interactions from past behavior. It prevents data leakage
    from future interactions into the training set.
    
    Parameters
    ----------
    df : pd.DataFrame
        Ratings dataframe with a 'timestamp' column.
    test_ratio : float
        Fraction of data to use for testing (most recent interactions).
    
    Returns
    -------
    pd.DataFrame
        Training set (older interactions).
    pd.DataFrame
        Test set (newer interactions).
    """
    if "timestamp" not in df.columns:
        logger.warning("No timestamp column found. Falling back to random split.")
        train_df, test_df = train_test_split(df, test_size=test_ratio, random_state=42)
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
    
    df_sorted = df.sort_values("timestamp")
    split_idx = int(len(df_sorted) * (1 - test_ratio))
    
    train_df = df_sorted.iloc[:split_idx].reset_index(drop=True)
    test_df = df_sorted.iloc[split_idx:].reset_index(drop=True)
    
    logger.info(
        f"Time-based split: {len(train_df)} train, {len(test_df)} test "
        f"(cutoff timestamp: {df_sorted['timestamp'].iloc[split_idx]})"
    )
    
    return train_df, test_df


# ---------------------------------------------------------------------------
# Convenience function: full pipeline
# ---------------------------------------------------------------------------

def prepare_data(
    filepath="data/ratings_Electronics.csv",
    min_user_ratings=5,
    min_item_ratings=5,
    test_ratio=0.2,
):
    """
    Run the full data preparation pipeline:
    load -> filter -> split -> create matrices.
    
    Returns
    -------
    dict
        Dictionary containing all data artifacts:
        - 'full_df': complete filtered dataframe
        - 'train_df': training dataframe
        - 'test_df': test dataframe
        - 'train_matrix': sparse user-item matrix for training
        - 'user_to_idx', 'item_to_idx': forward mappings
        - 'idx_to_user', 'idx_to_item': reverse mappings
        - 'n_users', 'n_items': dimensions
    """
    df = load_data(filepath)
    df = filter_data(df, min_user_ratings, min_item_ratings)
    train_df, test_df = time_based_split(df, test_ratio)
    
    train_matrix, user_to_idx, item_to_idx, idx_to_user, idx_to_item = \
        create_user_item_matrix(train_df)
    
    return {
        "full_df": df,
        "train_df": train_df,
        "test_df": test_df,
        "train_matrix": train_matrix,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "idx_to_user": idx_to_user,
        "idx_to_item": idx_to_item,
        "n_users": len(user_to_idx),
        "n_items": len(item_to_idx),
    }


