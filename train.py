"""
Training script — runs the full ML + NLP pipeline and saves trained models.

Usage:
    python train.py
    
This script:
1. Loads and preprocesses data (generates synthetic if needed)
2. Runs the NLP Catalog Extraction pipeline (spaCy NER)
3. Trains SVD matrix factorization (from scratch)
4. Builds the Enhanced Hybrid model (SVD + NLP content)
5. Evaluates both models and compares results
6. Saves all trained models and metadata to models/
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import prepare_data
from src.nlp_pipeline import CatalogExtractor
from src.model_cf import SVDRecommender
from src.hybrid import NLPContentRecommender, HybridRecommender
from src.evaluation import evaluate_model, compare_models
from src.utils import logger


def train_all_models():
    """Run the complete training and evaluation pipeline."""
    
    logger.info("=" * 60)
    logger.info("E-Commerce Recommendation Engine — Training Pipeline")
    logger.info("  SVD Matrix Factorization + NLP Catalog Extraction")
    logger.info("=" * 60)
    
    # ------------------------------------------------------------------
    # Step 1: Data Preparation
    # ------------------------------------------------------------------
    logger.info("\n[Step 1] Loading and preparing data...")
    
    # Delete old synthetic data so we regenerate with new descriptions
    data_path = "data/ratings_Electronics.csv"
    if os.path.exists(data_path):
        logger.info(f"Removing old data file to regenerate with NLP descriptions...")
        os.remove(data_path)
    
    data = prepare_data(
        filepath=data_path,
        min_user_ratings=5,
        min_item_ratings=5,
        test_ratio=0.2,
    )
    
    train_df = data["train_df"]
    test_df = data["test_df"]
    train_matrix = data["train_matrix"]
    user_to_idx = data["user_to_idx"]
    item_to_idx = data["item_to_idx"]
    idx_to_user = data["idx_to_user"]
    idx_to_item = data["idx_to_item"]
    all_item_ids = list(item_to_idx.keys())
    
    logger.info(
        f"Data ready: {data['n_users']} users, {data['n_items']} items, "
        f"{len(train_df)} train, {len(test_df)} test"
    )
    
    # ------------------------------------------------------------------
    # Step 2: NLP Catalog Extraction
    # ------------------------------------------------------------------
    logger.info("\n[Step 2] Running NLP Catalog Extraction Pipeline...")
    
    extractor = CatalogExtractor(use_pretrained=True)
    extractor.build_pipeline()
    
    # Build product data for extraction
    full_df = data["full_df"]
    if "description" in full_df.columns:
        product_data = (
            full_df.drop_duplicates("productId")[["productId", "description"]]
            .to_dict("records")
        )
    else:
        # Fallback: use category as description
        product_data = [
            {"productId": iid, "description": full_df[full_df["productId"] == iid]["category"].iloc[0]
             if "category" in full_df.columns else "electronic device"}
            for iid in all_item_ids
        ]
    
    extractor.extract_all(product_data)
    extractor.build_feature_matrix()
    
    # Log NLP stats
    nlp_stats = extractor.get_stats()
    logger.info(f"NLP Stats: {json.dumps(nlp_stats, indent=2)}")
    
    extractor.save("models/nlp_extractor.joblib")
    
    # ------------------------------------------------------------------
    # Step 3: Train SVD Matrix Factorization (from scratch)
    # ------------------------------------------------------------------
    logger.info("\n[Step 3] Training SVD Matrix Factorization (from scratch)...")
    svd_model = SVDRecommender(n_factors=50)
    svd_model.fit(train_matrix)
    svd_model.save("models/svd_scratch.joblib")
    
    # ------------------------------------------------------------------
    # Step 4: Build NLP Content Model
    # ------------------------------------------------------------------
    logger.info("\n[Step 4] Building NLP Content-Based Model...")
    nlp_content_model = NLPContentRecommender(extractor)
    nlp_content_model.fit()
    
    # ------------------------------------------------------------------
    # Step 5: Build Enhanced Hybrid Model
    # ------------------------------------------------------------------
    logger.info("\n[Step 5] Building Enhanced Hybrid Model (SVD + NLP)...")
    hybrid_model = HybridRecommender(
        svd_model=svd_model,
        nlp_content_model=nlp_content_model,
        alpha=0.7,
        cold_start_threshold=3,
    )
    hybrid_model.fit_counts(train_df, user_to_idx, item_to_idx, idx_to_item)
    
    # ------------------------------------------------------------------
    # Step 6: Evaluate Both Models
    # ------------------------------------------------------------------
    logger.info("\n[Step 6] Evaluating models...")
    
    K = 10
    
    # Evaluate SVD
    def svd_predict(uid, iid):
        if uid not in user_to_idx or iid not in item_to_idx:
            return 3.0
        return svd_model.predict(user_to_idx[uid], item_to_idx[iid])
    
    def svd_recommend(uid):
        if uid not in user_to_idx:
            return []
        rated = set(
            train_df[train_df["userId"] == uid]["productId"].map(
                lambda x: item_to_idx.get(x, -1)
            )
        )
        rated.discard(-1)
        recs = svd_model.recommend(user_to_idx[uid], n=K, rated_items=rated)
        return [(idx_to_item[idx], score) for idx, score in recs]
    
    svd_results = evaluate_model(
        "SVD (From Scratch)",
        svd_predict,
        svd_recommend,
        test_df,
        all_item_ids,
        k=K,
        max_users=100,
    )
    
    # Evaluate Hybrid
    def hybrid_predict(uid, iid):
        return hybrid_model.predict(uid, iid)
    
    def hybrid_recommend(uid):
        user_history = train_df[train_df["userId"] == uid]
        recs = hybrid_model.recommend(uid, all_item_ids, user_history, n=K)
        return [(r["item_id"], r["hybrid_score"]) for r in recs]
    
    hybrid_results = evaluate_model(
        "Hybrid (SVD + NLP)",
        hybrid_predict,
        hybrid_recommend,
        test_df,
        all_item_ids,
        k=K,
        max_users=100,
    )
    
    # ------------------------------------------------------------------
    # Step 7: Compare and Save Results
    # ------------------------------------------------------------------
    all_results = [svd_results, hybrid_results]
    comparison = compare_models(all_results)
    
    # Save results
    os.makedirs("models", exist_ok=True)
    comparison.to_csv("models/evaluation_results.csv")
    
    # Save metadata for the API
    metadata = {
        "n_users": data["n_users"],
        "n_items": data["n_items"],
        "n_train": len(train_df),
        "n_test": len(test_df),
        "models_trained": ["SVD (From Scratch)", "Hybrid (SVD + NLP)"],
        "evaluation_results": all_results,
        "nlp_stats": nlp_stats,
        "user_ids_sample": list(user_to_idx.keys())[:50],
        "item_ids_sample": list(item_to_idx.keys())[:50],
    }
    
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # Save mappings
    joblib.dump({
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "idx_to_user": idx_to_user,
        "idx_to_item": idx_to_item,
    }, "models/mappings.joblib")
    
    # Save NLP content similarity matrix
    joblib.dump({
        "similarity_matrix": nlp_content_model.similarity_matrix,
    }, "models/nlp_content_model.joblib")
    
    logger.info("\n" + "=" * 60)
    logger.info("Training complete! All models saved to models/")
    logger.info("=" * 60)
    
    return all_results


if __name__ == "__main__":
    train_all_models()


