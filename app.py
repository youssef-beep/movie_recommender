# app.py
import streamlit as st
import numpy as np
import pandas as pd
import json
from pathlib import Path

# ------------------ Paths ------------------
RESULTS = Path("results_recommender")
U_PATH  = RESULTS / "U_users.npy"
VT_PATH = RESULTS / "Vt_items.npy"
MAP_JS  = RESULTS / "mappings.json"
SIM_NPY = RESULTS / "movie_similarity.npy"
MOV_CSV = RESULTS / "movies_min.csv"
METRICS = RESULTS / "metrics.json"

st.set_page_config(page_title="🎬 Movie Recommender (Hybrid)", page_icon="🎬", layout="centered")
st.title("🎬 Movie Recommendation System — Hybrid (Content + CF)")

# ------------------ Load artifacts ------------------
@st.cache_resource
def load_factors():
    U  = np.load(U_PATH)
    Vt = np.load(VT_PATH)
    return U, Vt

@st.cache_resource
def load_maps():
    with open(MAP_JS, "r") as f:
        m = json.load(f)
    # convert JSON string keys back to int
    user2idx = {int(k): int(v) for k, v in m["user2idx"].items()}
    item2idx = {int(k): int(v) for k, v in m["item2idx"].items()}
    global_mean = float(m["global_mean"])
    return user2idx, item2idx, global_mean

@st.cache_resource
def load_similarity():
    return np.load(SIM_NPY)

@st.cache_data
def load_movies():
    return pd.read_csv(MOV_CSV)

def load_metrics():
    if METRICS.exists():
        try:
            with open(METRICS, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None

U, Vt = load_factors()
user2idx, item2idx, global_mean = load_maps()
sim_matrix = load_similarity()
movies = load_movies()
metrics = load_metrics()

movieid_set = set(movies["movieId"].astype(int).tolist())

# ------------------ Core functions ------------------
def predict_rating(user_raw: int, item_raw: int) -> float:
    """Predict rating = global mean + dot product in latent space."""
    u = user2idx.get(int(user_raw), None)
    i = item2idx.get(int(item_raw), None)
    if u is None or i is None:
        return global_mean
    est = global_mean + float(U[u, :].dot(Vt[:, i]))
    return float(np.clip(est, 0.5, 5.0))

def content_candidates(title: str, topk: int = 40):
    """Find movies with similar genres using cosine similarity."""
    idx = movies[movies["title"].str.contains(title, case=False, na=False, regex=False)].index
    if len(idx) == 0:
        return []
    idx = idx[0]
    sims = list(enumerate(sim_matrix[idx]))
    sims = sorted(sims, key=lambda x: x[1], reverse=True)[1:topk+1]
    return [i for i,_ in sims]

def hybrid_recommend(seed_title: str, user_id: int, topn: int = 5, pool: int = 60):
    """Content-based candidates re-ranked with CF predicted ratings."""
    cand_idx = content_candidates(seed_title, topk=pool)
    if not cand_idx:
        return pd.DataFrame(columns=["title", "genres", "est_rating"])
    cand_ids = movies.iloc[cand_idx]["movieId"].astype(int).tolist()
    # keep only movies that exist in factors
    cand_ids = [mid for mid in cand_ids if mid in movieid_set and int(mid) in item2idx]
    scored = [(mid, predict_rating(user_id, int(mid))) for mid in cand_ids]
    scored = sorted(scored, key=lambda x: x[1], reverse=True)[:topn]
    if not scored:
        return pd.DataFrame(columns=["title", "genres", "est_rating"])
    top_ids = [mid for mid,_ in scored]
    df = movies[movies["movieId"].isin(top_ids)][["movieId","title","genres"]].copy()
    est_map = {mid: est for mid, est in scored}
    df["est_rating"] = df["movieId"].map(est_map).round(2)
    return df.sort_values("est_rating", ascending=False).reset_index(drop=True)

# ------------------ UI ------------------
st.caption("Hybrid = content-based (genres cosine) → CF re-ranking with TruncatedSVD latent factors.")

# Search box
with st.expander("🔎 Search for a movie"):
    seed_query = st.text_input("Type a movie title:", value="Toy Story")
    if seed_query.strip():
        matches = movies[movies["title"].str.contains(seed_query, case=False, na=False, regex=False)].head(20)
        if not matches.empty:
            st.write("Matches:")
            st.write(matches[["title", "genres"]].reset_index(drop=True))
        else:
            st.info("No matches found. Try another keyword.")

# Main controls
title_list = movies["title"].tolist()
default_title = "Toy Story (1995)" if "Toy Story (1995)" in title_list else title_list[0]

c1, c2 = st.columns([2,1])
with c1:
    seed = st.selectbox("🎬 Pick a movie you like:", title_list, index=title_list.index(default_title))
with c2:
    topn = st.number_input("Top-N recommendations", min_value=3, max_value=20, value=5, step=1)

c3, c4 = st.columns([1,1])
with c3:
    user_id = st.number_input("User ID (from dataset)", min_value=1, max_value=100000, value=1, step=1)
with c4:
    pool = st.slider("Candidate pool size", min_value=20, max_value=150, value=60, step=10)

# Show training metrics
if metrics:
    st.caption(f"CF metrics (test set): RMSE **{metrics.get('rmse', '–'):.3f}**, MAE **{metrics.get('mae','–'):.3f}**")

# Recommend button
if st.button("🚀 Recommend"):
    recs = hybrid_recommend(seed, user_id=int(user_id), topn=int(topn), pool=int(pool))
    if recs.empty:
        st.warning("No recommendations found.")
    else:
        st.subheader("⭐ Top Recommendations")
        for _, row in recs.iterrows():
            st.write(f"**{row['title']}** — _{row['genres']}_ | Pred. rating: **{row['est_rating']}**")
