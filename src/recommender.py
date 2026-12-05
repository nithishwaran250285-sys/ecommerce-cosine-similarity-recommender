import os
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel


class ProductRecommender:
    """Memory-efficient Content-Based Product Recommender using TF-IDF + Cosine Similarity."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.vectorizer = joblib.load(os.path.join(models_dir, "tfidf_vectorizer.joblib"))
        self.tfidf_matrix = joblib.load(os.path.join(models_dir, "tfidf_matrix.joblib"))
        self.df = joblib.load(os.path.join(models_dir, "cleaned_products.joblib"))

    def search_products(self, keyword: str, limit: int = 50) -> pd.DataFrame:
        """Filter catalog products matching a keyword in title, brand, or category."""
        if not keyword or not keyword.strip():
            return self.df.head(limit)
        q = keyword.strip().lower()
        mask = (
            self.df["product_name"].str.lower().str.contains(q, na=False, regex=False) |
            self.df["brand_display"].str.lower().str.contains(q, na=False, regex=False) |
            self.df["main_category"].str.lower().str.contains(q, na=False, regex=False)
        )
        return self.df[mask].head(limit)

    def recommend(
        self,
        product_idx: int,
        top_n: int = 10,
        same_category_only: bool = False,
        max_price: Optional[float] = None,
        min_discount: float = 0.0,
        price_proximity_boost: bool = True
    ) -> pd.DataFrame:
        """
        Return Top-N similar products for a given catalog index.
        Uses linear_kernel on L2-normalized TF-IDF vectors (= exact Cosine Similarity).
        """
        query_vec = self.tfidf_matrix[product_idx]
        sim_scores = linear_kernel(query_vec, self.tfidf_matrix).flatten()
        sim_scores[product_idx] = -1.0  # Exclude the query product itself

        query_row = self.df.iloc[product_idx]
        query_price = float(query_row["discounted_price"])

        # Lightweight price-proximity tie-breaker (±30% of query product price)
        ranking_scores = sim_scores.copy()
        if price_proximity_boost and query_price > 0:
            prices = self.df["discounted_price"].to_numpy(dtype=float)
            within_band = np.abs(prices - query_price) <= (0.30 * query_price)
            ranking_scores = ranking_scores + np.where(within_band, 0.015, 0.0)

        # Apply sidebar candidate filters
        valid_mask = np.ones(len(self.df), dtype=bool)
        valid_mask[product_idx] = False

        if same_category_only:
            valid_mask &= (self.df["main_category"].values == query_row["main_category"])
        if max_price is not None:
            valid_mask &= (self.df["discounted_price"].values <= max_price)
        if min_discount > 0:
            valid_mask &= (self.df["discount_percentage"].values >= min_discount)

        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) == 0:
            return pd.DataFrame()

        # Select and sort Top-N candidates by descending ranking score
        valid_scores = ranking_scores[valid_indices]
        top_k = min(top_n, len(valid_indices))
        top_local_order = np.argpartition(valid_scores, -top_k)[-top_k:]
        top_local_order = top_local_order[np.argsort(valid_scores[top_local_order])[::-1]]
        top_indices = valid_indices[top_local_order]

        results = self.df.iloc[top_indices].copy()
        results["similarity_score"] = sim_scores[top_indices].round(4)
        results["match_pct"] = (results["similarity_score"] * 100).clip(0, 100).round(1)
        return results.reset_index(drop=True)