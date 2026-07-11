# 🛒 E-Commerce Recommendation Engine

**Collaborative Filtering with SVD Matrix Factorization**

A production-quality recommendation system built from scratch, demonstrating deep understanding of linear algebra, matrix factorization, and ML evaluation. Designed for the Amazon ML Summer School portfolio.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    React Frontend                       │
│  Dashboard │ Recommendations │ NLP Explorer │ Explorer  │
└──────────────────────┬──────────────────────────────────┘
                       │ REST API
┌──────────────────────▼──────────────────────────────────┐
│                  FastAPI Backend                        │
│  /api/recommend  /api/nlp/extract  /api/models/compare  │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│              ML Pipeline (src/)                         │
│ data_loader → nlp_pipeline → model_cf → hybrid → eval   │
└─────────────────────────────────────────────────────────┘
```

## 📊 Models Implemented

| Model | Approach | Key Feature |
|-------|----------|-------------|
| **NLP Extractor** | spaCy NER Pipeline | Extracts COLOR, BRAND, MATERIAL, etc. |
| **SVD (Scratch)** | From-scratch matrix factorization | `R ≈ U × Σ × V^T` |
| **Enhanced Hybrid**| CF + NLP Content Blending | `score = α·CF + (1-α)·NLP` |

## 🚀 Quick Start

### 1. Install Python Dependencies & NLP Models

```bash
pip install -r requirements.txt
pip install -r backend/requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Train Models

```bash
python train.py
```

This will:
- Generate synthetic product data with realistic descriptions
- Run the spaCy NER pipeline to extract product attributes
- Train the SVD and Enhanced Hybrid models
- Evaluate and save results to `models/`

### 3. Start the Backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 4. Start the Frontend

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173` to see the dashboard.

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **RMSE** | Root Mean Squared Error — rating prediction accuracy |
| **MAE** | Mean Absolute Error — average prediction error |
| **Precision@K** | Of top-K recommended items, how many are relevant? |
| **Recall@K** | Of all relevant items, how many appear in top-K? |
| **NDCG@K** | Are relevant items ranked higher? (order-aware) |
| **Coverage** | What fraction of items ever get recommended? |

## 🧮 Mathematical Background

### Singular Value Decomposition (SVD)

The user-item matrix **R** (m users × n items) is decomposed as:

```
R ≈ U × Σ × V^T
```

- **U** (m × k): User latent factors — encodes user preferences
- **Σ** (k × k): Singular values — factor importance weights
- **V^T** (k × n): Item latent factors — encodes item characteristics
- **k**: Number of latent factors (hyperparameter)

### Cosine Similarity

Measures the angle between two vectors in rating space:

```
sim(a, b) = (a · b) / (‖a‖ × ‖b‖)
```

Values range from -1 (opposite) to 1 (identical). Used for finding similar users/items.

## 📁 Project Structure

```
ml project/
├── src/                    # ML pipeline modules
│   ├── data_loader.py      # Data loading & preprocessing
│   ├── nlp_pipeline.py     # spaCy NER entity extraction
│   ├── model_cf.py         # SVD Matrix Factorization
│   ├── hybrid.py           # NLP-enhanced Hybrid recommender
│   ├── evaluation.py       # Evaluation metrics
│   └── utils.py            # Shared utilities
├── backend/                # FastAPI REST API
│   └── main.py             # API server & endpoints
├── frontend/               # React dashboard
│   └── src/
│       ├── pages/          # Dashboard, Recommendations, Explorer
│       └── api.js          # API client
├── train.py                # Training pipeline
├── data/                   # Dataset (generated or downloaded)
└── models/                 # Trained model artifacts
```

## 🔗 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/metadata` | GET | Dataset & NLP statistics |
| `/api/users/{id}/history` | GET | User's rating history |
| `/api/recommend/{id}` | GET | Hybrid recommendations with NER features |
| `/api/similar/{id}` | GET | NER-based similar items |
| `/api/models/compare` | GET | Model comparison metrics |
| `/api/items` | GET | Browse item catalog |
| `/api/nlp/extract` | POST | Live entity extraction demo |
| `/api/nlp/entities/{id}`| GET | Get extracted entities for an item |

## 🎓 Why This Stands Out

- **Linear Algebra**: SVD decomposition, cosine similarity, matrix operations
- **ML Fundamentals**: Train/test split, hyperparameter tuning, overfitting analysis
- **Engineering**: Modular code, REST API, React dashboard, end-to-end pipeline


## 📚 References

- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix Factorization Techniques for Recommender Systems. IEEE Computer.
- Linden, G., Smith, B., & York, J. (2003). Amazon.com Recommendations: Item-to-Item Collaborative Filtering.
- Funk, S. (2006). Netflix Update: Try This at Home (Funk SVD).


