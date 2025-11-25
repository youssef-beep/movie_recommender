# 🎬 Movie Recommendation System (Hybrid)

This project implements a **Hybrid Movie Recommender** using the [MovieLens Small dataset](https://grouplens.org/datasets/movielens/).  
It combines:

- **Collaborative Filtering (CF)** via **TruncatedSVD** latent factors  
- **Content-Based Filtering (CBF)** via cosine similarity of movie genres  
- **Hybrid Recommendation** = CBF candidate pool re-ranked by CF predicted ratings  

The system is wrapped in an interactive **Streamlit app**.

---

## 📂 Project Structure

movie_recommender/
│
├── recommender_notebook.ipynb # Training, evaluation, artifact generation
├── app.py # Streamlit app (interactive recommendations)
├── ml-latest-small.zip # MovieLens dataset (downloaded locally)
├── results_recommender/ # Saved artifacts
│ ├── U_users.npy # User latent factors
│ ├── Vt_items.npy # Item latent factors
│ ├── mappings.json # ID mappings + global mean
│ ├── movie_similarity.npy # Genre cosine similarity matrix
│ ├── movies_min.csv # Movie info (id, title, genres)
│ ├── metrics.json # RMSE & MAE results
│ └── ...
└── requirements.txt # Dependencies