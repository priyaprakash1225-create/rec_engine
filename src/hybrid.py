"""
Enhanced Hybrid Recommender: SVD Collaborative Filtering + NLP Content Features

Combines collaborative filtering (SVD matrix factorization) with
NER-extracted content features to generate recommendations.

The key innovation: instead of using raw TF-IDF on product text (noisy,
bag-of-words), we use the NLP pipeline to extract structured entities
(COLOR, BRAND, MATERIAL, FEATURE, CATEGORY) and build clean,
semantic feature vectors for content-based similarity.

Blending Strategy:
    score = α × CF_score + (1 - α) × NLP_content_score
    
    Where α dynamically adjusts based on item popularity:
    - Items with many ratings: α → high (trust collaborative signal)
    - New items with few ratings (cold-start): α → low (trust NLP content)
"""

import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import logger, timer


class NLPContentRecommender:
    """
    Content-based recommender powered by NER-extracted entity features.
    
    Instead of computing similarity from raw text (TF-IDF), this uses
    structured entity features extracted by the CatalogExtractor:
    - COLOR: black, white, silver...
    - BRAND: sony, samsung, anker...
    - MATERIAL: leather, aluminum, silicone...
    - FEATURE: wireless, bluetooth, noise-canceling...
    - CATEGORY: headphones, speaker, keyboard...
    
    Similarity is computed as cosine similarity between multi-hot
    encoded entity feature vectors.
    
    Parameters
    ----------
    catalog_extractor : CatalogExtractor
        A fitted CatalogExtractor instance with feature_matrix built.
    """
    
    def __init__(self, catalog_extractor):
        self.extractor = catalog_extractor
        self.similarity_matrix = None
    
    @timer
    def fit(self):
        """
        Compute pairwise item similarity from NER entity features.
        """
        if self.extractor.feature_matrix is None:
            raise RuntimeError(
                "CatalogExtractor feature matrix not built. "
                "Call extractor.build_feature_matrix() first."
            )
        
        self.similarity_matrix = cosine_similarity(self.extractor.feature_matrix)
        np.fill_diagonal(self.similarity_matrix, 0)
        
        logger.info(
            f"NLP content similarity matrix computed: "
            f"{self.similarity_matrix.shape[0]} × {self.similarity_matrix.shape[1]}"
        )
    
    def get_similar_items(self, item_id, n=10):
        """
        Find items with similar NER-extracted attributes.
        
        Parameters
        ----------
        item_id : str
            Target item ID.
        n : int
            Number of similar items to return.
        
        Returns
        -------
        list of tuple
            List of (item_id, similarity_score) tuples.
        """
        if item_id not in self.extractor.item_to_idx:
            return []
        
        idx = self.extractor.item_to_idx[item_id]
        similarities = self.similarity_matrix[idx]
        top_indices = np.argsort(similarities)[::-1][:n]
        
        return [
            (self.extractor.item_ids[i], float(similarities[i]))
            for i in top_indices
            if similarities[i] > 0
        ]
    
    def score_items(self, liked_item_ids, candidate_item_ids):
        """
        Score candidate items based on their NER entity similarity
        to items the user has liked.
        
        Parameters
        ----------
        liked_item_ids : list of str
            Items the user rated highly (e.g., rating >= 4).
        candidate_item_ids : list of str
            Items to score.
        
        Returns
        -------
        dict
            Mapping from item_id -> NLP content similarity score.
        """
        scores = {}
        liked_indices = [
            self.extractor.item_to_idx[iid]
            for iid in liked_item_ids
            if iid in self.extractor.item_to_idx
        ]
        
        if not liked_indices:
            return {iid: 0.0 for iid in candidate_item_ids}
        
        for iid in candidate_item_ids:
            if iid not in self.extractor.item_to_idx:
                scores[iid] = 0.0
                continue
            idx = self.extractor.item_to_idx[iid]
            sim_scores = self.similarity_matrix[idx, liked_indices]
            scores[iid] = float(np.mean(sim_scores))
        
        return scores


class HybridRecommender:
    """
    Hybrid recommender blending SVD collaborative filtering with
    NLP-powered content features.
    
    The blending weight α controls the balance:
    - α = 1.0 → pure collaborative filtering (SVD)
    - α = 0.0 → pure NLP content-based
    - α = 0.7 → typical good balance
    
    For cold-start items (few ratings), α is automatically reduced
    to rely more on NLP content similarity, which only needs the
    product description to work.
    
    Parameters
    ----------
    svd_model : SVDRecommender
        Trained SVD collaborative filtering model.
    nlp_content_model : NLPContentRecommender
        Fitted NLP content-based model.
    alpha : float
        Default blending weight for CF (0 to 1).
    cold_start_threshold : int
        Items with fewer ratings than this use reduced α.
    """
    
    def __init__(self, svd_model, nlp_content_model, alpha=0.7, cold_start_threshold=3):
        self.svd_model = svd_model
        self.nlp_content_model = nlp_content_model
        self.alpha = alpha
        self.cold_start_threshold = cold_start_threshold
        self.item_rating_counts = None
        self.user_to_idx = None
        self.item_to_idx = None
        self.idx_to_item = None
    
    def fit_counts(self, train_df, user_to_idx, item_to_idx, idx_to_item):
        """
        Set up mappings and compute per-item rating counts for cold-start detection.
        
        Parameters
        ----------
        train_df : pd.DataFrame
            Training data.
        user_to_idx : dict
            User ID to matrix index mapping.
        item_to_idx : dict
            Item ID to matrix index mapping.
        idx_to_item : dict
            Matrix index to item ID mapping.
        """
        self.item_rating_counts = train_df["productId"].value_counts().to_dict()
        self.user_to_idx = user_to_idx
        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        logger.info(
            f"Hybrid model configured: {len(self.item_rating_counts)} items, "
            f"α={self.alpha}, cold-start threshold={self.cold_start_threshold}"
        )
    
    def _get_alpha(self, item_id):
        """
        Dynamically adjust α based on item popularity.
        Items with few ratings get lower α (more content-based).
        """
        count = self.item_rating_counts.get(item_id, 0)
        if count >= self.cold_start_threshold:
            return self.alpha
        else:
            # Scale α down linearly for cold-start items
            return self.alpha * (count / self.cold_start_threshold) / 3
    
    def predict(self, user_id, item_id):
        """
        Predict rating using the hybrid blend.
        
        Parameters
        ----------
        user_id : str
            User ID.
        item_id : str
            Item ID.
        
        Returns
        -------
        float
            Blended predicted rating.
        """
        # CF prediction from SVD
        if user_id in self.user_to_idx and item_id in self.item_to_idx:
            cf_score = self.svd_model.predict(
                self.user_to_idx[user_id],
                self.item_to_idx[item_id],
            )
        else:
            cf_score = self.svd_model.global_mean or 3.0
        
        return cf_score  # For rating prediction, CF is primary
    
    def recommend(self, user_id, all_item_ids, rated_items_df, n=10):
        """
        Generate hybrid top-N recommendations.
        
        Parameters
        ----------
        user_id : str
            Target user ID.
        all_item_ids : list of str
            All possible item IDs.
        rated_items_df : pd.DataFrame
            User's rating history.
        n : int
            Number of recommendations.
        
        Returns
        -------
        list of dict
            Recommendations with hybrid_score, cf_score, content_score,
            alpha_used, and matched_entities.
        """
        rated_set = set(rated_items_df["productId"].unique())
        candidates = [iid for iid in all_item_ids if iid not in rated_set]
        
        if not candidates:
            return []
        
        # Get items the user liked (for NLP content scoring)
        liked_items = rated_items_df[rated_items_df["Rating"] >= 4.0]["productId"].tolist()
        
        # NLP content scores for all candidates
        content_scores = self.nlp_content_model.score_items(liked_items, candidates)
        
        # Normalize content scores to rating scale [1, 5]
        max_cs = max(content_scores.values()) if content_scores else 1.0
        max_cs = max_cs if max_cs > 0 else 1.0
        content_scores_scaled = {
            k: 1.0 + 4.0 * (v / max_cs) for k, v in content_scores.items()
        }
        
        # Get user index for SVD predictions
        user_idx = self.user_to_idx.get(user_id)
        
        results = []
        for iid in candidates:
            # CF score from SVD
            item_idx = self.item_to_idx.get(iid)
            if user_idx is not None and item_idx is not None:
                cf_score = self.svd_model.predict(user_idx, item_idx)
            else:
                cf_score = self.svd_model.global_mean or 3.0
            
            # NLP content score
            cs = content_scores_scaled.get(iid, 3.0)
            
            # Dynamic alpha
            a = self._get_alpha(iid)
            
            # Blend
            hybrid_score = a * cf_score + (1 - a) * cs
            
            # Get entities for explainability
            entities = self.nlp_content_model.extractor.get_item_entities(iid)
            
            results.append({
                "item_id": iid,
                "hybrid_score": round(hybrid_score, 3),
                "cf_score": round(cf_score, 3),
                "content_score": round(content_scores.get(iid, 0.0), 4),
                "alpha_used": round(a, 3),
                "entities": entities,
            })
        
        results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return results[:n]


