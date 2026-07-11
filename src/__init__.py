"""
E-Commerce Recommendation Engine — ML Pipeline

Modules:
    data_loader     — Data loading, filtering, and train/test splitting
    nlp_pipeline    — NER-based product attribute extraction (spaCy)
    model_cf        — SVD Matrix Factorization (from scratch)
    hybrid          — Enhanced Hybrid Recommender (SVD + NLP Content)
    evaluation      — RMSE, MAE, Precision@K, Recall@K, NDCG@K, Coverage
    utils           — Shared utilities, logging, timing
"""


