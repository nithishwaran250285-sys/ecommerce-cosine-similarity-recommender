%%writefile /content/ecommerce-cosine-similarity-recommender/app.py
import numpy as np
import plotly.express as px
import streamlit as st
from src.recommender import ProductRecommender

st.set_page_config(
    page_title="E-Commerce Cosine-Similarity Recommender",
    page_icon="🛒",
    layout="wide"
)

@st.cache_resource
def load_engine():
    return ProductRecommender(models_dir="models")

engine = load_engine()
df = engine.df

st.title("🛒 E-Commerce Product Recommender System")
st.caption("Content-Based Filtering powered by TF-IDF Vectorization & Cosine Similarity (Flipkart Catalog)")

st.sidebar.header("⚙️ Recommendation Controls")
top_n = st.sidebar.slider("Number of Recommendations (Top-N)", 5, 20, 9, 1)
same_cat = st.sidebar.checkbox("Restrict to Same Main Category", value=False)
price_boost = st.sidebar.checkbox("Prioritize Similar Price Range (±30%)", value=True)
use_price_cap = st.sidebar.checkbox("Filter by Maximum Price (INR)", value=False)
max_price = st.sidebar.number_input("Max Discounted Price (Rs.)", 50, 100000, 2000, 100) if use_price_cap else None
min_discount = st.sidebar.slider("Minimum Discount (%)", 0, 80, 0, 5)

tab_rec, tab_eda = st.tabs(["🔍 Product Recommender", "📊 Catalog Analytics (EDA)"])

with tab_rec:
    c_search, c_sel = st.columns([1, 2])
    with c_search:
        search_query = st.text_input(
            "Search product by keyword, brand, or category",
            placeholder="e.g., cycling shorts, shoes, watch..."
        )
    filtered_df = engine.search_products(search_query, limit=100)

    if filtered_df.empty:
        st.warning("No matching products found. Try another keyword.")
        st.stop()

    with c_sel:
        selected_idx = st.selectbox(
            "Select a Query Product",
            filtered_df.index.tolist(),
            format_func=lambda i: (
                f"{df.loc[i, 'product_name'][:75]} | "
                f"{df.loc[i, 'main_category']} | Rs. {df.loc[i, 'discounted_price']:,.0f}"
            )
        )

    q_item = df.loc[selected_idx]
    st.subheader("Selected Product")
    with st.container(border=True):
        q1, q2 = st.columns([1, 4])
        with q1:
            try:
                st.image(q_item["image_url"], width=140)
            except Exception:
                st.info("No image")
        with q2:
            st.markdown(f"#### {q_item['product_name']}")
            st.write(
                f"**Brand:** {q_item['brand_display']}  |  "
                f"**Category:** {q_item['main_category']} › {q_item['sub_category']}"
            )
            st.markdown(
                f"**Price:** :green[**Rs. {q_item['discounted_price']:,.0f}**] "
                f"~~Rs. {q_item['retail_price']:,.0f}~~ "
                f"(:orange[**{q_item['discount_percentage']:.0f}% OFF**])"
            )
            st.caption(str(q_item["description"])[:260] + "...")

    st.divider()
    recs = engine.recommend(selected_idx, top_n, same_cat, max_price, min_discount, price_boost)
    st.subheader(f"Top {len(recs)} Similar Product Recommendations")

    if recs.empty:
        st.info("No recommendations match your active filters. Try relaxing the price or discount limits.")
    else:
        for row_start in range(0, len(recs), 3):
            cols = st.columns(3)
            for col_i, (_, rec) in enumerate(recs.iloc[row_start:row_start + 3].iterrows()):
                with cols[col_i]:
                    with st.container(border=True):
                        try:
                            st.image(rec["image_url"], width=130)
                        except Exception:
                            pass
                        st.markdown(f":blue-background[**Match: {rec['match_pct']:.1f}%**]")
                        title = rec["product_name"]
                        st.markdown(f"**{title[:68]}{'...' if len(title) > 68 else ''}**")
                        st.caption(f"{rec['brand_display']} • {rec['sub_category'][:28]}")
                        st.markdown(
                            f":green[**Rs. {rec['discounted_price']:,.0f}**] "
                            f"~~Rs. {rec['retail_price']:,.0f}~~ "
                            f"(:orange[{rec['discount_percentage']:.0f}% OFF])"
                        )
                        st.progress(min(max(float(rec["similarity_score"]), 0.0), 1.0))

with tab_eda:
    st.subheader("Catalog Exploratory Data Analysis")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Unique Products", f"{len(df):,}")
    k2.metric("Main Categories", f"{df['main_category'].nunique():,}")
    k3.metric("Median Selling Price", f"Rs. {df['discounted_price'].median():,.0f}")
    k4.metric("Average Discount", f"{df['discount_percentage'].mean():.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        top_cats = df["main_category"].value_counts().head(10).reset_index()
        top_cats.columns = ["Category", "Count"]
        st.plotly_chart(
            px.bar(
                top_cats.iloc[::-1], x="Count", y="Category", orientation="h",
                title="Top 10 Product Categories", color_discrete_sequence=["#1B365D"]
            ),
            use_container_width=True
        )
    with c2:
        st.plotly_chart(
            px.histogram(
                df, x="discount_percentage", nbins=25,
                title="Promotional Discount Percentage Distribution",
                color_discrete_sequence=["#2A9D8F"]
            ),
            use_container_width=True
        )

    price_subset = df[df["discounted_price"] > 0].copy()
    price_subset["log10_price"] = np.log10(price_subset["discounted_price"])
    st.plotly_chart(
        px.histogram(
            price_subset, x="log10_price", nbins=35,
            title="Discounted Price Distribution (Log10 Scale)",
            color_discrete_sequence=["#3A6EA5"]
        ),
        use_container_width=True
    )