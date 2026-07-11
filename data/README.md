# Dataset

## Amazon Electronics Reviews

This project uses the **Amazon Electronics Reviews** dataset.

### Download Options

**Option 1: Kaggle**
1. Go to: https://www.kaggle.com/datasets/saurav9786/amazon-product-reviews
2. Download the CSV file
3. Place it in this `data/` directory as `ratings_Electronics.csv`

**Option 2: Generate Synthetic Data**
If you don't have the dataset, the `data_loader.py` module can generate realistic synthetic data for development and testing:

```python
from src.data_loader import generate_synthetic_data
generate_synthetic_data(n_users=1000, n_items=500, n_interactions=50000)
```

### Expected Format

The CSV file should have these columns:
| Column | Type | Description |
|--------|------|-------------|
| userId | string | Unique user identifier |
| productId | string | Unique product identifier (ASIN) |
| Rating | float | Rating from 1.0 to 5.0 |
| timestamp | int | Unix timestamp of the review |


