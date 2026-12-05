import ast
import os
import re
import joblib
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Paths
DATA_PATH = os.path.join("data", "flipkart_com-ecommerce_sample.csv")
MODELS_DIR = "models"
PLACEHOLDER_IMG = "https://via.placeholder.com/220x220.png?text=No+Image"

# Domain-specific boilerplate words to strip from e-commerce descriptions
CUSTOM_STOPWORDS = {
    "buy", "online", "flipkart", "flipkartcom", "rs", "inr", "free", "shipping",
    "cash", "delivery", "genuine", "products", "product", "replacement",
    "guarantee", "day", "days", "india", "shop", "price", "specifications",
    "key", "features", "general", "sales", "package", "brand", "model"
}


def setup_nltk():
    """Ensure required NLTK corpora are available."""
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


def parse_category_tree(cat_str: str):
    """Extract main_category, sub_category, and full cleaned path from nested list string."""
    if pd.isna(cat_str):
        return "Miscellaneous", "General", ""
    try:
        parsed = ast.literal_eval(cat_str)
        raw_path = parsed[0] if isinstance(parsed, list) and parsed else str(cat_str)
    except (ValueError, SyntaxError):
        raw_path = str(cat_str).strip("[]\"' ")

    parts = [p.strip() for p in raw_path.split(">>") if p.strip()]
    main_cat = parts[0] if len(parts) >= 1 else "Miscellaneous"
    sub_cat = parts[1] if len(parts) >= 2 else main_cat
    full_path = " ".join(parts)
    return main_cat, sub_cat, full_path


def parse_first_image(img_str: str) -> str:
    """Extract the first thumbnail image URL safely."""
    if pd.isna(img_str):
        return PLACEHOLDER_IMG
    try:
        urls = ast.literal_eval(img_str)
        if isinstance(urls, list) and urls:
            return str(urls[0])
    except (ValueError, SyntaxError):
        pass
    return PLACEHOLDER_IMG


def parse_specifications(spec_str: str) -> str:
    """Extract key/value strings from Flipkart's Ruby-style product_specifications field."""
    if pd.isna(spec_str):
        return ""
    tokens = re.findall(r'"(?:key|value)"\s*=>\s*"([^"]+)"', str(spec_str))
    return " ".join(tokens)


def build_text_cleaner():
    """Create a fast text cleaning + lemmatization function."""
    try:
        stop_words = set(stopwords.words("english")).union(CUSTOM_STOPWORDS)
        lemmatizer = WordNetLemmatizer()
        use_lemma = True
    except LookupError:
        stop_words = CUSTOM_STOPWORDS
        lemmatizer = None
        use_lemma = False

    def clean_text(text: str) -> str:
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r"<[^>]+>", " ", text)           # Remove HTML tags
        text = re.sub(r"http\S+|www\.\S+", " ", text)  # Remove URLs
        text = re.sub(r"[^a-z0-9\s]", " ", text)       # Keep alphanumerics
        words = text.split()
        cleaned = []
        for w in words:
            if len(w) <= 1 or w in stop_words:
                continue
            cleaned.append(lemmatizer.lemmatize(w) if use_lemma else w)
        return " ".join(cleaned)

    return clean_text


def preprocess_dataset(csv_path: str = DATA_PATH) -> pd.DataFrame:
    print(f"[1/5] Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"      Raw shape: {df.shape}")

    # Drop irrelevant columns and remove duplicates
    df = df.drop(columns=["crawl_timestamp"], errors="ignore")
    df = df.drop_duplicates(subset=["pid"]).drop_duplicates(subset=["product_name"])
    df = df.reset_index(drop=True)
    print(f"[2/5] After deduplication: {df.shape}")

    # Parse category hierarchy
    cat_parsed = df["product_category_tree"].apply(parse_category_tree)
    df["main_category"] = [c[0] for c in cat_parsed]
    df["sub_category"] = [c[1] for c in cat_parsed]
    df["category_text"] = [c[2] for c in cat_parsed]

    # Parse primary image URL & structured specifications
    df["image_url"] = df["image"].apply(parse_first_image)
    df["spec_text"] = df["product_specifications"].apply(parse_specifications)

    # Handle missing prices via category median imputation
    for col in ["retail_price", "discounted_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        cat_medians = df.groupby("main_category")[col].transform("median")
        df[col] = df[col].fillna(cat_medians).fillna(df[col].median())

    # Enforce logical constraint: discounted_price <= retail_price
    df["discounted_price"] = np.minimum(df["discounted_price"], df["retail_price"])

    # Engineer discount_percentage
    df["discount_percentage"] = np.where(
        df["retail_price"] > 0,
        ((df["retail_price"] - df["discounted_price"]) / df["retail_price"]) * 100.0,
        0.0
    ).round(1)

    # Coerce ratings for EDA
    df["numeric_rating"] = pd.to_numeric(df["product_rating"], errors="coerce")

    # Handle missing text fields carefully
    # Leave missing brands blank in metadata soup to avoid falsely linking unrelated unbranded items
    df["brand_display"] = df["brand"].fillna("Unbranded").astype(str).str.strip()
    df["brand_clean_src"] = df["brand"].fillna("").astype(str)
    df["description"] = df["description"].fillna(
        df["product_name"].fillna("") + " " + df["category_text"]
    )

    print("[3/5] Sanitizing text and engineering weighted metadata soup...")
    setup_nltk()
    clean_text = build_text_cleaner()

    clean_name = df["product_name"].apply(clean_text)
    clean_main = df["main_category"].apply(clean_text)
    clean_sub = df["sub_category"].apply(clean_text)
    clean_cat_full = df["category_text"].apply(clean_text)
    clean_brand = df["brand_clean_src"].apply(clean_text)
    clean_desc = df["description"].apply(clean_text)
    clean_specs = df["spec_text"].apply(clean_text)

    # Weighted Metadata Soup: repeat high-signal fields (title, main category, brand)
    df["clean_title"] = clean_name
    df["combined_features"] = (
        clean_name + " " + clean_name + " " +
        clean_main + " " + clean_main + " " +
        clean_sub + " " + clean_cat_full + " " +
        clean_brand + " " + clean_brand + " " +
        clean_desc + " " + clean_specs
    ).str.strip()

    # Keep only columns needed for inference, evaluation, and dashboard
    keep_cols = [
        "uniq_id", "pid", "product_name", "brand_display",
        "main_category", "sub_category", "product_url", "image_url",
        "retail_price", "discounted_price", "discount_percentage",
        "numeric_rating", "description", "clean_title", "combined_features"
    ]
    return df[keep_cols].reset_index(drop=True)


def train_and_save():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'.\n"
            "Download 'flipkart_com-ecommerce_sample.csv' from:\n"
            "https://www.kaggle.com/datasets/PromptCloudHQ/flipkart-products\n"
            "and place it inside the 'data/' directory."
        )

    df = preprocess_dataset(DATA_PATH)

    print("[4/5] Fitting TF-IDF Vectorizer (10,000 features, (1,2)-grams, L2 norm)...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        norm="l2"
    )
    tfidf_matrix = vectorizer.fit_transform(df["combined_features"])
    print(f"      TF-IDF sparse matrix shape: {tfidf_matrix.shape} "
          f"(nnz={tfidf_matrix.nnz:,})")

    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[5/5] Saving model artifacts to '{MODELS_DIR}/'...")
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(tfidf_matrix, os.path.join(MODELS_DIR, "tfidf_matrix.joblib"))
    joblib.dump(df, os.path.join(MODELS_DIR, "cleaned_products.joblib"))
    print("Done! Training pipeline completed successfully.")


if __name__ == "__main__":
    train_and_save()