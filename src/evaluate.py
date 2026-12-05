import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    rel = np.asarray(relevances[:k], dtype=float)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2))
    return float(np.sum((2.0 ** rel - 1.0) / discounts))


def evaluate_matrix(df: pd.DataFrame, matrix, test_indices: np.ndarray):
    main_cats = df["main_category"].values
    sub_cats = df["sub_category"].values

    p5_main, p10_main, p5_sub, ndcg10_list, latencies_ms = [], [], [], [], []

    for idx in test_indices:
        t0 = time.perf_counter()
        scores = linear_kernel(matrix[idx], matrix).flatten()
        scores[idx] = -1.0
        top10 = np.argpartition(scores, -10)[-10:]
        top10 = top10[np.argsort(scores[top10])[::-1]]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        q_main = main_cats[idx]
        q_sub = sub_cats[idx]

        # Binary precision checks
        top5 = top10[:5]
        p5_main.append(np.mean(main_cats[top5] == q_main))
        p10_main.append(np.mean(main_cats[top10] == q_main))
        p5_sub.append(np.mean(sub_cats[top5] == q_sub))

        # Graded relevance for NDCG@10: 2 = exact sub-category, 1 = same main category, 0 = other
        rel = np.where(
            sub_cats[top10] == q_sub, 2.0,
            np.where(main_cats[top10] == q_main, 1.0, 0.0)
        )
        ideal_rel = np.sort(
            np.where(
                sub_cats == q_sub, 2.0,
                np.where(main_cats == q_main, 1.0, 0.0)
            )
        )[::-1][1:11]  # Exclude self (index 0)

        idcg = dcg_at_k(ideal_rel, 10)
        ndcg10_list.append(dcg_at_k(rel, 10) / idcg if idcg > 0 else 0.0)

    return {
        "Precision@5 (Main Category)": f"{np.mean(p5_main) * 100:.1f}%",
        "Precision@10 (Main Category)": f"{np.mean(p10_main) * 100:.1f}%",
        "Precision@5 (Sub-Category)": f"{np.mean(p5_sub) * 100:.1f}%",
        "NDCG@10": f"{np.mean(ndcg10_list):.2f}",
        "Avg Query Latency": f"{np.mean(latencies_ms):.1f} ms"
    }


def main():
    models_dir = "models"
    df = joblib.load(os.path.join(models_dir, "cleaned_products.joblib"))
    proposed_matrix = joblib.load(os.path.join(models_dir, "tfidf_matrix.joblib"))

    # Build Title-Only Baseline matrix for comparison
    baseline_vec = TfidfVectorizer(max_features=5000, stop_words="english")
    baseline_matrix = baseline_vec.fit_transform(df["clean_title"].fillna(""))

    # Stratified sample of 500 query products across main categories
    rng = np.random.default_rng(42)
    sample_size = min(500, len(df))
    test_indices = rng.choice(len(df), size=sample_size, replace=False)

    print(f"Running offline evaluation across {sample_size} test products...\n")
    baseline_res = evaluate_matrix(df, baseline_matrix, test_indices)
    proposed_res = evaluate_matrix(df, proposed_matrix, test_indices)

    summary_df = pd.DataFrame({
        "Baseline (Title Only)": baseline_res,
        "Proposed (Full Metadata + Bigrams)": proposed_res
    })
    print(summary_df.to_string())

    # Qualitative Sanity Check
    print("\n--- Qualitative Sanity Check (Sample Query) ---")
    sample_idx = 0
    q = df.iloc[sample_idx]
    print(f"Query: {q['product_name']} | {q['main_category']} >> {q['sub_category']} | Rs. {q['discounted_price']:.0f}")
    scores = linear_kernel(proposed_matrix[sample_idx], proposed_matrix).flatten()
    scores[sample_idx] = -1.0
    top5 = np.argsort(scores)[::-1][:5]
    for rank, idx in enumerate(top5, 1):
        r = df.iloc[idx]
        print(f"  {rank}. {r['product_name'][:65]} | Sim: {scores[idx]:.3f} | Rs. {r['discounted_price']:.0f}")


if __name__ == "__main__":
    main()