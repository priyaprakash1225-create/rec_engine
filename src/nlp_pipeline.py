"""
NLP Catalog Quality Pipeline — Named Entity Recognition for Product Attributes

Uses spaCy's EntityRuler (rule-based) combined with a pre-trained NER model
to extract structured product attributes from unstructured text descriptions.

This converts messy text like:
    "Amazing black wireless bluetooth headphones with leather ear cushions"
    
Into structured entities:
    {COLOR: ["black"], FEATURE: ["wireless", "bluetooth"],
     CATEGORY: ["headphones"], MATERIAL: ["leather"]}

These structured features then feed into the Hybrid Recommender as
semantically rich content vectors, replacing the naive TF-IDF approach.

NLP Concepts Demonstrated:
    - Named Entity Recognition (NER)
    - Rule-based pattern matching (EntityRuler)
    - Token-level text processing
    - Multi-hot feature encoding from extracted entities
    - Cosine similarity on structured feature vectors
"""

import numpy as np
import os
import joblib
from collections import defaultdict
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import logger, timer


# ---------------------------------------------------------------------------
# Entity Pattern Definitions
# ---------------------------------------------------------------------------

# These dictionaries define the rules for extracting product attributes.
# In a production system, these would be learned from data or maintained
# by a catalog team. For our project, we define comprehensive patterns
# covering common e-commerce product attributes.

COLOR_PATTERNS = [
    "black", "white", "red", "blue", "green", "yellow", "orange", "purple",
    "pink", "gray", "grey", "silver", "gold", "brown", "navy", "teal",
    "maroon", "beige", "ivory", "coral", "turquoise", "magenta", "indigo",
    "rose gold", "matte black", "space gray", "midnight blue",
]

MATERIAL_PATTERNS = [
    "leather", "plastic", "metal", "aluminum", "aluminium", "steel",
    "stainless steel", "carbon fiber", "silicone", "rubber", "wood",
    "bamboo", "titanium", "copper", "nylon", "polyester", "cotton",
    "ceramic", "glass", "fabric", "mesh", "foam", "gel", "chrome",
]

SIZE_PATTERNS = [
    "small", "medium", "large", "extra large", "xl", "xxl", "2xl",
    "compact", "mini", "full size", "portable", "slim", "ultra-thin",
    "lightweight", "heavy duty", "oversized",
]

FEATURE_PATTERNS = [
    "wireless", "bluetooth", "wifi", "wi-fi", "usb-c", "usb", "hdmi",
    "noise-canceling", "noise canceling", "noise cancelling",
    "waterproof", "water-resistant", "dustproof", "shockproof",
    "rechargeable", "fast charging", "quick charge",
    "touchscreen", "touch screen", "led", "lcd", "oled", "amoled",
    "stereo", "surround sound", "bass boost", "hi-fi", "hd",
    "smart", "ai-powered", "voice control", "alexa", "google assistant",
    "solar powered", "energy efficient", "eco-friendly",
    "adjustable", "foldable", "detachable", "magnetic", "ergonomic",
    "anti-glare", "backlit", "rgb", "programmable",
    "dual", "triple", "quad",
]

CATEGORY_PATTERNS = [
    "headphones", "earbuds", "earphones", "speaker", "speakers",
    "charger", "cable", "adapter", "hub", "dock",
    "case", "cover", "protector", "screen protector",
    "keyboard", "mouse", "mousepad", "webcam", "microphone",
    "monitor", "display", "laptop stand", "tablet stand",
    "battery", "power bank", "power supply",
    "camera", "lens", "tripod", "gimbal",
    "router", "modem", "switch", "extender",
    "watch", "fitness tracker", "smartwatch",
    "drone", "controller", "gamepad", "joystick",
    "hard drive", "ssd", "flash drive", "memory card", "sd card",
    "printer", "scanner",
    "light", "lamp", "bulb", "strip light",
]

BRAND_PATTERNS = [
    "sony", "samsung", "apple", "bose", "jbl", "anker", "logitech",
    "corsair", "razer", "sennheiser", "beats", "philips", "lg",
    "panasonic", "kindle", "gopro", "fitbit", "garmin", "asus",
    "hp", "dell", "lenovo", "acer", "microsoft", "google", "oneplus",
    "xiaomi", "huawei", "belkin", "sandisk", "western digital",
]


class CatalogExtractor:
    """
    NLP-based product attribute extractor using spaCy.
    
    Combines:
    1. EntityRuler — deterministic, pattern-based extraction (reliable baseline)
    2. Pre-trained NER — catches brand names, product types, and entities
       not covered by rules
    
    The extracted entities are converted into multi-hot encoded feature vectors
    for computing content-based similarity between products.
    
    Parameters
    ----------
    use_pretrained : bool
        Whether to also load spaCy's pre-trained NER model (en_core_web_sm).
        Set False if the model is not installed.
    """
    
    ENTITY_LABELS = ["COLOR", "MATERIAL", "SIZE", "FEATURE", "CATEGORY", "BRAND"]
    
    def __init__(self, use_pretrained=True):
        self.use_pretrained = use_pretrained
        self.nlp = None
        self.vocabulary = {}      # label -> list of unique values seen
        self.item_entities = {}   # item_id -> {label: [values]}
        self.feature_names = []   # ordered list of all feature names
        self.feature_matrix = None
        self.item_ids = []
        self.item_to_idx = {}
    
    @timer
    def build_pipeline(self):
        """
        Build the spaCy NLP pipeline with EntityRuler patterns.
        
        The EntityRuler is added BEFORE the built-in NER so that
        our domain-specific rules take priority over generic NER.
        """
        import spacy
        
        if self.use_pretrained:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                logger.info("Loaded spaCy pre-trained model: en_core_web_sm")
            except OSError:
                logger.warning(
                    "en_core_web_sm not found. Using blank model. "
                    "Install with: python -m spacy download en_core_web_sm"
                )
                self.nlp = spacy.blank("en")
                self.use_pretrained = False
        else:
            self.nlp = spacy.blank("en")
        
        # Build EntityRuler patterns
        ruler = self.nlp.add_pipe("entity_ruler", before="ner" if self.use_pretrained else None)
        
        patterns = []
        pattern_defs = [
            ("COLOR", COLOR_PATTERNS),
            ("MATERIAL", MATERIAL_PATTERNS),
            ("SIZE", SIZE_PATTERNS),
            ("FEATURE", FEATURE_PATTERNS),
            ("CATEGORY", CATEGORY_PATTERNS),
            ("BRAND", BRAND_PATTERNS),
        ]
        
        for label, terms in pattern_defs:
            for term in terms:
                # Single-token pattern
                if " " not in term and "-" not in term:
                    patterns.append({
                        "label": label,
                        "pattern": [{"LOWER": term.lower()}],
                    })
                else:
                    # Multi-token pattern
                    tokens = term.lower().replace("-", " ").split()
                    patterns.append({
                        "label": label,
                        "pattern": [{"LOWER": t} for t in tokens],
                    })
        
        ruler.add_patterns(patterns)
        
        logger.info(
            f"EntityRuler loaded with {len(patterns)} patterns across "
            f"{len(pattern_defs)} entity types"
        )
    
    def extract_entities(self, text):
        """
        Extract structured entities from a product description.
        
        Parameters
        ----------
        text : str
            Raw product description text.
        
        Returns
        -------
        dict
            Mapping of entity_label -> list of extracted values.
            Example: {"COLOR": ["black"], "FEATURE": ["wireless", "bluetooth"]}
        """
        if self.nlp is None:
            self.build_pipeline()
        
        doc = self.nlp(text.lower())
        
        entities = defaultdict(list)
        seen = set()
        
        for ent in doc.ents:
            label = ent.label_
            value = ent.text.strip()
            key = (label, value)
            
            # Only keep our custom entity types, skip duplicates
            if label in self.ENTITY_LABELS and key not in seen:
                entities[label].append(value)
                seen.add(key)
        
        return dict(entities)
    
    @timer
    def extract_all(self, product_data):
        """
        Extract entities for all products and build the vocabulary.
        
        Parameters
        ----------
        product_data : list of dict
            Each dict must have 'productId' and 'description' keys.
        
        Returns
        -------
        dict
            Mapping of item_id -> extracted entities.
        """
        if self.nlp is None:
            self.build_pipeline()
        
        self.item_entities = {}
        vocab_sets = defaultdict(set)
        
        for item in product_data:
            item_id = item["productId"]
            text = item.get("description", "")
            
            entities = self.extract_entities(text)
            self.item_entities[item_id] = entities
            
            # Build vocabulary
            for label, values in entities.items():
                for val in values:
                    vocab_sets[label].add(val)
        
        # Convert vocabulary sets to sorted lists
        self.vocabulary = {
            label: sorted(values)
            for label, values in vocab_sets.items()
        }
        
        total_entities = sum(len(v) for v in self.vocabulary.values())
        items_with_entities = sum(
            1 for ents in self.item_entities.values() if any(ents.values())
        )
        
        logger.info(
            f"NLP extraction complete: {len(product_data)} products, "
            f"{items_with_entities} with entities, "
            f"{total_entities} unique entity values across "
            f"{len(self.vocabulary)} types"
        )
        
        # Log per-type stats
        for label, values in sorted(self.vocabulary.items()):
            logger.info(f"  {label}: {len(values)} unique values")
        
        return self.item_entities
    
    @timer
    def build_feature_matrix(self):
        """
        Convert extracted entities into a multi-hot encoded feature matrix.
        
        Each unique (label, value) pair becomes a feature dimension.
        Products with that entity get a 1 in that dimension, 0 otherwise.
        
        Returns
        -------
        scipy.sparse.csr_matrix
            Sparse feature matrix (n_items × n_features).
        """
        # Build feature name list: "COLOR:black", "FEATURE:wireless", etc.
        self.feature_names = []
        feature_index = {}
        
        for label in self.ENTITY_LABELS:
            if label in self.vocabulary:
                for value in self.vocabulary[label]:
                    fname = f"{label}:{value}"
                    feature_index[fname] = len(self.feature_names)
                    self.feature_names.append(fname)
        
        n_features = len(self.feature_names)
        
        # Build item list and index
        self.item_ids = sorted(self.item_entities.keys())
        self.item_to_idx = {iid: i for i, iid in enumerate(self.item_ids)}
        
        n_items = len(self.item_ids)
        
        # Build sparse matrix
        rows, cols, data = [], [], []
        
        for item_id in self.item_ids:
            item_idx = self.item_to_idx[item_id]
            entities = self.item_entities.get(item_id, {})
            
            for label, values in entities.items():
                for value in values:
                    fname = f"{label}:{value}"
                    if fname in feature_index:
                        rows.append(item_idx)
                        cols.append(feature_index[fname])
                        data.append(1.0)
        
        self.feature_matrix = sparse.csr_matrix(
            (data, (rows, cols)),
            shape=(n_items, n_features),
        )
        
        logger.info(
            f"Feature matrix built: {n_items} items × {n_features} features, "
            f"density = {self.feature_matrix.nnz / (n_items * n_features):.4f}"
        )
        
        return self.feature_matrix
    
    def get_entity_similarity(self, item_a_id, item_b_id):
        """
        Compute cosine similarity between two items based on their
        NER-extracted entity features.
        
        Parameters
        ----------
        item_a_id, item_b_id : str
            Product IDs to compare.
        
        Returns
        -------
        float
            Cosine similarity between 0 and 1.
        """
        if self.feature_matrix is None:
            raise RuntimeError("Feature matrix not built. Call build_feature_matrix() first.")
        
        if item_a_id not in self.item_to_idx or item_b_id not in self.item_to_idx:
            return 0.0
        
        idx_a = self.item_to_idx[item_a_id]
        idx_b = self.item_to_idx[item_b_id]
        
        vec_a = self.feature_matrix[idx_a]
        vec_b = self.feature_matrix[idx_b]
        
        sim = cosine_similarity(vec_a, vec_b)
        return float(sim[0, 0])
    
    def get_similar_items(self, item_id, n=10):
        """
        Find the N most similar items based on NER entity features.
        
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
        if self.feature_matrix is None:
            raise RuntimeError("Feature matrix not built.")
        
        if item_id not in self.item_to_idx:
            return []
        
        idx = self.item_to_idx[item_id]
        item_vec = self.feature_matrix[idx]
        
        # Compute similarity with all other items
        similarities = cosine_similarity(item_vec, self.feature_matrix).flatten()
        similarities[idx] = 0  # exclude self
        
        top_indices = np.argsort(similarities)[::-1][:n]
        
        return [
            (self.item_ids[i], float(similarities[i]))
            for i in top_indices
            if similarities[i] > 0
        ]
    
    def get_item_entities(self, item_id):
        """Get the extracted entities for a specific item."""
        return self.item_entities.get(item_id, {})
    
    def get_stats(self):
        """
        Get summary statistics about the NLP extraction results.
        
        Returns
        -------
        dict
            Statistics including entity counts, coverage, etc.
        """
        total_items = len(self.item_entities)
        items_with_entities = sum(
            1 for ents in self.item_entities.values()
            if any(v for v in ents.values())
        )
        
        entity_counts = {}
        for label in self.ENTITY_LABELS:
            count = sum(
                len(ents.get(label, []))
                for ents in self.item_entities.values()
            )
            entity_counts[label] = count
        
        return {
            "total_items": total_items,
            "items_with_entities": items_with_entities,
            "coverage": round(items_with_entities / total_items, 4) if total_items > 0 else 0,
            "entity_counts": entity_counts,
            "vocabulary_sizes": {
                label: len(vals) for label, vals in self.vocabulary.items()
            },
            "n_features": len(self.feature_names),
        }
    
    def save(self, path="models/nlp_extractor.joblib"):
        """Save the extractor state (vocabulary, entities, feature matrix)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "vocabulary": self.vocabulary,
            "item_entities": self.item_entities,
            "feature_names": self.feature_names,
            "feature_matrix": self.feature_matrix,
            "item_ids": self.item_ids,
            "item_to_idx": self.item_to_idx,
        }, path)
        logger.info(f"NLP extractor saved to {path}")
    
    def load(self, path="models/nlp_extractor.joblib"):
        """Load a previously saved extractor state."""
        data = joblib.load(path)
        self.vocabulary = data["vocabulary"]
        self.item_entities = data["item_entities"]
        self.feature_names = data["feature_names"]
        self.feature_matrix = data["feature_matrix"]
        self.item_ids = data["item_ids"]
        self.item_to_idx = data["item_to_idx"]
        logger.info(f"NLP extractor loaded from {path}")


