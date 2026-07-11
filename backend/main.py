"""
FastAPI backend for the E-Commerce Recommendation Engine.

Serves SVD + NLP Hybrid models via REST API endpoints.
Includes NLP entity extraction endpoints for the live demo.

Run with: uvicorn backend.main:app --reload --port 8000
"""

import os
import sys
import json
import numpy as np
import joblib
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Global model store
# ---------------------------------------------------------------------------
models = {}


def load_models():
    """Load all trained models and metadata from disk."""
    models_dir = PROJECT_ROOT / "models"
    
    if not models_dir.exists():
        raise RuntimeError(
            "Models directory not found. Run 'python train.py' first."
        )
    
    # Load metadata
    meta_path = models_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            models["metadata"] = json.load(f)
    else:
        models["metadata"] = {}
    
    # Load mappings
    map_path = models_dir / "mappings.joblib"
    if map_path.exists():
        models["mappings"] = joblib.load(map_path)
    
    # Load SVD scratch model
    svd_path = models_dir / "svd_scratch.joblib"
    if svd_path.exists():
        models["svd_scratch"] = joblib.load(svd_path)
    
    # Load NLP extractor
    nlp_path = models_dir / "nlp_extractor.joblib"
    if nlp_path.exists():
        models["nlp_extractor"] = joblib.load(nlp_path)
    
    # Load NLP content similarity
    nlp_content_path = models_dir / "nlp_content_model.joblib"
    if nlp_content_path.exists():
        models["nlp_content"] = joblib.load(nlp_content_path)
    
    # Load training data for user history lookups
    import pandas as pd
    data_path = PROJECT_ROOT / "data" / "ratings_Electronics.csv"
    if data_path.exists():
        models["ratings_df"] = pd.read_csv(data_path)
    
    # Build the spaCy pipeline for live extraction
    try:
        from src.nlp_pipeline import CatalogExtractor
        extractor = CatalogExtractor(use_pretrained=True)
        extractor.build_pipeline()
        models["live_extractor"] = extractor
    except Exception as e:
        print(f"[WARNING] Could not build live NLP extractor: {e}")
    
    print(f"[INFO] Loaded models: {list(models.keys())}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    try:
        load_models()
    except Exception as e:
        print(f"[WARNING] Could not load models: {e}")
        print("[WARNING] Run 'python train.py' to train models first.")
    yield


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="E-Commerce Recommendation Engine API",
    description="SVD Matrix Factorization + NLP Catalog Extraction",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------

class ExtractRequest(BaseModel):
    text: str


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": list(models.keys()),
    }


@app.get("/api/metadata")
async def get_metadata():
    """Get dataset and training metadata."""
    meta = models.get("metadata", {})
    return {
        "n_users": meta.get("n_users", 0),
        "n_items": meta.get("n_items", 0),
        "n_train": meta.get("n_train", 0),
        "n_test": meta.get("n_test", 0),
        "models_trained": meta.get("models_trained", []),
        "nlp_stats": meta.get("nlp_stats", {}),
    }


@app.get("/api/users")
async def get_users(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Get list of users with their interaction counts."""
    df = models.get("ratings_df")
    if df is None:
        raise HTTPException(404, "Ratings data not loaded")
    
    user_stats = (
        df.groupby("userId")
        .agg(n_ratings=("Rating", "count"), avg_rating=("Rating", "mean"))
        .reset_index()
        .sort_values("n_ratings", ascending=False)
    )
    
    total = len(user_stats)
    page = user_stats.iloc[offset : offset + limit]
    
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "users": [
            {
                "user_id": row["userId"],
                "n_ratings": int(row["n_ratings"]),
                "avg_rating": round(float(row["avg_rating"]), 2),
            }
            for _, row in page.iterrows()
        ],
    }


@app.get("/api/users/{user_id}/history")
async def get_user_history(user_id: str):
    """Get a user's rating history."""
    df = models.get("ratings_df")
    if df is None:
        raise HTTPException(404, "Ratings data not loaded")
    
    user_df = df[df["userId"] == user_id]
    if user_df.empty:
        raise HTTPException(404, f"User '{user_id}' not found")
    
    history = user_df.sort_values("Rating", ascending=False)
    
    # Get NLP entities for each rated item
    nlp_data = models.get("nlp_extractor")
    
    ratings = []
    for _, row in history.head(50).iterrows():
        entry = {
            "product_id": row["productId"],
            "rating": float(row["Rating"]),
            "category": row.get("category", "Unknown"),
            "description": row.get("description", ""),
        }
        if nlp_data:
            entry["entities"] = nlp_data.get("item_entities", {}).get(row["productId"], {})
        ratings.append(entry)
    
    return {
        "user_id": user_id,
        "n_ratings": len(history),
        "avg_rating": round(float(history["Rating"].mean()), 2),
        "ratings": ratings,
    }


@app.get("/api/recommend/{user_id}")
async def get_recommendations(
    user_id: str,
    model: str = Query("hybrid", enum=["svd", "hybrid"]),
    n: int = Query(10, ge=1, le=50),
):
    """
    Get top-N recommendations for a user.
    
    Models:
    - svd: From-scratch SVD Matrix Factorization (R ≈ U × Σ × V^T)
    - hybrid: SVD + NLP Content-based blending with dynamic α
    """
    mappings = models.get("mappings")
    df = models.get("ratings_df")
    
    if mappings is None:
        raise HTTPException(503, "Models not loaded. Run train.py first.")
    
    user_to_idx = mappings["user_to_idx"]
    item_to_idx = mappings["item_to_idx"]
    idx_to_item = mappings["idx_to_item"]
    
    if user_id not in user_to_idx:
        raise HTTPException(404, f"User '{user_id}' not found in training data")
    
    user_idx = user_to_idx[user_id]
    rated_items = set(df[df["userId"] == user_id]["productId"]) if df is not None else set()
    nlp_data = models.get("nlp_extractor")
    
    recommendations = []
    
    if model == "svd":
        svd_data = models.get("svd_scratch")
        if svd_data is None:
            raise HTTPException(503, "SVD model not loaded")
        
        pred_matrix = svd_data["predictions_matrix"]
        preds = []
        for item_idx in range(pred_matrix.shape[1]):
            iid = idx_to_item[item_idx]
            if iid in rated_items:
                continue
            preds.append((iid, float(pred_matrix[user_idx, item_idx])))
        
        preds.sort(key=lambda x: x[1], reverse=True)
        for i, (iid, score) in enumerate(preds[:n]):
            rec = {
                "item_id": iid,
                "predicted_rating": round(score, 2),
                "rank": i + 1,
            }
            if nlp_data:
                rec["entities"] = nlp_data.get("item_entities", {}).get(iid, {})
            recommendations.append(rec)
    
    elif model == "hybrid":
        svd_data = models.get("svd_scratch")
        nlp_content = models.get("nlp_content")
        
        if svd_data is None or nlp_data is None or nlp_content is None:
            raise HTTPException(503, "Hybrid model components not loaded")
        
        pred_matrix = svd_data["predictions_matrix"]
        content_sim = nlp_content["similarity_matrix"]
        nlp_items = nlp_data["item_ids"]
        nlp_item_idx = nlp_data["item_to_idx"]
        item_entities = nlp_data.get("item_entities", {})
        item_counts = df["productId"].value_counts().to_dict() if df is not None else {}
        
        all_items = list(item_to_idx.keys())
        candidates = [iid for iid in all_items if iid not in rated_items]
        
        # Get user's liked items for content scoring
        user_history = df[df["userId"] == user_id] if df is not None else None
        liked = []
        if user_history is not None:
            liked = user_history[user_history["Rating"] >= 4.0]["productId"].tolist()
        
        liked_indices = [nlp_item_idx[iid] for iid in liked if iid in nlp_item_idx]
        
        preds = []
        for iid in candidates:
            # CF score from SVD
            item_idx_cf = item_to_idx.get(iid)
            if item_idx_cf is not None:
                cf_score = float(pred_matrix[user_idx, item_idx_cf])
            else:
                cf_score = 3.0
            
            # NLP content score
            cs = 0.0
            if iid in nlp_item_idx and liked_indices:
                c_idx = nlp_item_idx[iid]
                cs = float(np.mean(content_sim[c_idx, liked_indices]))
            
            # Dynamic alpha (cold-start aware)
            count = item_counts.get(iid, 0)
            alpha = 0.7 if count >= 3 else 0.7 * (count / 3) / 3
            
            hybrid_score = alpha * cf_score + (1 - alpha) * (1.0 + 4.0 * cs)
            preds.append((iid, hybrid_score, cf_score, cs))
        
        preds.sort(key=lambda x: x[1], reverse=True)
        for i, (iid, score, cf, cs) in enumerate(preds[:n]):
            rec = {
                "item_id": iid,
                "predicted_rating": round(score, 2),
                "rank": i + 1,
                "cf_score": round(cf, 2),
                "content_score": round(cs, 4),
                "entities": item_entities.get(iid, {}),
            }
            recommendations.append(rec)
    
    return {
        "user_id": user_id,
        "model": model,
        "n_recommendations": len(recommendations),
        "recommendations": recommendations,
    }


@app.get("/api/similar/{item_id}")
async def get_similar_items(
    item_id: str,
    n: int = Query(10, ge=1, le=50),
):
    """Get similar items using NER entity-based similarity."""
    nlp_data = models.get("nlp_extractor")
    nlp_content = models.get("nlp_content")
    
    if nlp_data is None or nlp_content is None:
        raise HTTPException(503, "NLP models not loaded")
    
    nlp_items = nlp_data["item_ids"]
    nlp_item_idx = nlp_data["item_to_idx"]
    item_entities = nlp_data.get("item_entities", {})
    content_sim = nlp_content["similarity_matrix"]
    
    if item_id not in nlp_item_idx:
        raise HTTPException(404, f"Item '{item_id}' not found")
    
    idx = nlp_item_idx[item_id]
    similarities = content_sim[idx]
    top_indices = np.argsort(similarities)[::-1][:n]
    
    similar = []
    for i in top_indices:
        if similarities[i] <= 0:
            continue
        sim_id = nlp_items[int(i)]
        similar.append({
            "item_id": sim_id,
            "similarity": round(float(similarities[i]), 4),
            "entities": item_entities.get(sim_id, {}),
        })
    
    return {
        "item_id": item_id,
        "entities": item_entities.get(item_id, {}),
        "similar_items": similar,
    }


@app.get("/api/models/compare")
async def compare_models_endpoint():
    """Get side-by-side model evaluation metrics."""
    meta = models.get("metadata", {})
    results = meta.get("evaluation_results", [])
    
    if not results:
        raise HTTPException(404, "No evaluation results found. Run train.py first.")
    
    return {
        "models": results,
        "dataset_info": {
            "n_users": meta.get("n_users", 0),
            "n_items": meta.get("n_items", 0),
            "n_train": meta.get("n_train", 0),
            "n_test": meta.get("n_test", 0),
        },
    }


@app.get("/api/items")
async def get_items(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Get list of items with their rating stats and NLP entities."""
    df = models.get("ratings_df")
    if df is None:
        raise HTTPException(404, "Ratings data not loaded")
    
    nlp_data = models.get("nlp_extractor")
    item_entities = nlp_data.get("item_entities", {}) if nlp_data else {}
    
    item_stats = (
        df.groupby("productId")
        .agg(
            n_ratings=("Rating", "count"),
            avg_rating=("Rating", "mean"),
        )
        .reset_index()
        .sort_values("n_ratings", ascending=False)
    )
    
    # Add category
    if "category" in df.columns:
        cats = df.drop_duplicates("productId").set_index("productId")["category"]
        item_stats["category"] = item_stats["productId"].map(cats)
    
    # Add description
    if "description" in df.columns:
        descs = df.drop_duplicates("productId").set_index("productId")["description"]
        item_stats["description"] = item_stats["productId"].map(descs)
    
    total = len(item_stats)
    page = item_stats.iloc[offset : offset + limit]
    
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [
            {
                "product_id": row["productId"],
                "n_ratings": int(row["n_ratings"]),
                "avg_rating": round(float(row["avg_rating"]), 2),
                "category": str(row.get("category", "Unknown")),
                "description": str(row.get("description", "")),
                "entities": item_entities.get(row["productId"], {}),
            }
            for _, row in page.iterrows()
        ],
    }


# ---------------------------------------------------------------------------
# NLP Endpoints (live extraction demo)
# ---------------------------------------------------------------------------

@app.post("/api/nlp/extract")
async def extract_entities(req: ExtractRequest):
    """
    Live NLP entity extraction — pass any product description text
    and get back structured entities.
    
    This is the live demo endpoint for the NLP Explorer page.
    """
    extractor = models.get("live_extractor")
    if extractor is None:
        raise HTTPException(503, "NLP extractor not available")
    
    entities = extractor.extract_entities(req.text)
    
    # Count total entities extracted
    total = sum(len(v) for v in entities.values())
    
    return {
        "text": req.text,
        "entities": entities,
        "total_entities": total,
    }


@app.get("/api/nlp/entities/{item_id}")
async def get_item_entities(item_id: str):
    """Get the NER-extracted entities for a specific item."""
    nlp_data = models.get("nlp_extractor")
    if nlp_data is None:
        raise HTTPException(503, "NLP extractor not loaded")
    
    item_entities = nlp_data.get("item_entities", {})
    if item_id not in item_entities:
        raise HTTPException(404, f"Item '{item_id}' not found")
    
    df = models.get("ratings_df")
    description = ""
    if df is not None and "description" in df.columns:
        item_rows = df[df["productId"] == item_id]
        if not item_rows.empty:
            description = str(item_rows.iloc[0].get("description", ""))
    
    return {
        "item_id": item_id,
        "description": description,
        "entities": item_entities[item_id],
    }


@app.get("/api/nlp/stats")
async def get_nlp_stats():
    """Get NLP pipeline extraction statistics."""
    meta = models.get("metadata", {})
    nlp_stats = meta.get("nlp_stats", {})
    
    if not nlp_stats:
        raise HTTPException(404, "NLP stats not available. Run train.py first.")
    
    return nlp_stats


