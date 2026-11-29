"""Public Streamlit interface for Spotify Audio Lab."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from spotify_audio_lab.core import PREDICTION_FEATURES, RECOMMENDATION_FEATURES, manual_pca, prepare_tracks, recommend_tracks, standardize_features

DATA_PATH, MODEL_PATH = ROOT / "data" / "demo_tracks.csv", ROOT / "models" / "popularity_rf.joblib"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
GITHUB_URL = "https://github.com/srinjayisaha/spotify-popularity-analysis"
st.set_page_config(page_title="Spotify Audio Lab", page_icon=":material/graphic_eq:", layout="wide")


@st.cache_data
def load_tracks(path: Path) -> pd.DataFrame:
    """Load portable demo data using the shared cleaning contract."""
    if not path.exists():
        raise FileNotFoundError("Demo data is missing. Run scripts/prepare_demo_assets.py locally.")
    return prepare_tracks(pd.read_csv(path))


@st.cache_resource
def load_model(path: Path):
    """Load the compact prediction model when available."""
    return joblib.load(path) if path.exists() else None


st.title("Spotify Audio Lab", icon=":material/graphic_eq:")
st.write("Explore Spotify audio features, find similar tracks, and see how well those features estimate popularity.")
st.caption("Portfolio project • Python, pandas, NumPy, scikit-learn, Plotly, and Streamlit")
try:
    tracks = load_tracks(DATA_PATH)
except (OSError, ValueError) as error:
    st.error(f"The app could not load its demo data: {error}")
    st.stop()
scaled_tracks = standardize_features(tracks)
overview, explore, recommend, predict, foundations, about = st.tabs(["Overview", "Explore", "Similar tracks", "Popularity model", "Mathematical foundations", "About"])

with overview:
    st.header("What this project does", icon=":material/visibility:")
    st.write("Each track is represented by measurable audio attributes. You can inspect long-run patterns, retrieve tracks with similar audio profiles, and test a regression model trained to estimate the source dataset's popularity score.")
    first, second, third = st.columns(3)
    first.metric("Demo tracks", f"{len(tracks):,}")
    second.metric("Recommendation features", len(RECOMMENDATION_FEATURES))
    third.metric("Prediction features", len(PREDICTION_FEATURES))
    st.subheader("How to use the app")
    st.markdown("1. In **Explore**, select an audio measure and popularity threshold.\n2. In **Similar tracks**, choose a seed track and the similarity/popularity trade-off.\n3. In **Popularity model**, enter a hypothetical audio profile and interpret the output as a conditional estimate—not a causal claim.")
    st.info("The calculations use audio metadata only. Lyrics, release marketing, artist audience, playlist placement, geography, and time are not modeled.", icon=":material/info:")

with explore:
    st.header("Audio characteristics across release years", icon=":material/show_chart:")
    metric = st.selectbox("Audio characteristic", [*RECOMMENDATION_FEATURES, "speechiness", "instrumentalness", "liveness"], key="trend_metric")
    cutoff = st.slider("Minimum Spotify popularity score", 0, 100, 50, key="trend_cutoff")
    analysis_tracks = load_tracks(ROOT / "data" / "analysis_tracks.csv")
    filtered = analysis_tracks.loc[(analysis_tracks["popularity"] >= cutoff) & analysis_tracks["year"].notna()].copy()
    trend = filtered.groupby("year", as_index=False).agg(mean_value=(metric, "mean"), track_count=(metric, "size"))
    if trend.empty:
        st.warning("No tracks satisfy this filter. Lower the popularity threshold.")
    else:
        figure = px.line(trend, x="year", y="mean_value", markers=True, hover_data={"track_count": True}, labels={"year": "Release year", "mean_value": f"Mean {metric} (dataset units)", "track_count": "Tracks"})
        st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
        st.caption(f"Each point is an annual mean; hover to see the track count. This random sample contains {len(filtered):,} tracks after filtering. Small annual counts can make means unstable. Tempo is in BPM; loudness is in dB; most other features range from 0 to 1. The source catalog itself is not a representative sample of all music.")

with recommend:
    st.header("Find tracks with similar audio profiles", icon=":material/library_music:")
    st.write("Features are standardized before comparison so tempo and loudness do not dominate variables measured on 0–1 scales.")
    query = st.text_input("Search title or artist", placeholder="Type part of a title or artist name")
    selector = tracks.loc[tracks["name"].str.contains(query, case=False, regex=False) | tracks["artists"].str.contains(query, case=False, regex=False)].nlargest(2_000, "popularity").copy()
    if selector.empty:
        st.info("No tracks match that search. Try another title or artist.")
    else:
        selector["label"] = selector["name"] + " — " + selector["artists"]
        label = st.selectbox("Seed track", selector["label"].tolist(), key="seed_track")
        position = int(selector.index[selector["label"] == label][0])
        seed = tracks.iloc[position]
        st.caption(f"Selected: {seed['name']} · {seed['artists']} · Spotify popularity {int(seed['popularity'])}/100")
        alpha = st.slider("Weight given to audio similarity", 0.0, 1.0, 0.8, 0.05, help="1.0 uses cosine similarity alone; 0.0 ranks by source popularity alone.")
        with st.expander("Filter recommendations"):
            popularity_range = st.slider("Spotify popularity range", 0, 100, (0, 100), help="Filters the source popularity score; it is not a measure of how familiar a song is to you.")
            exclude_artist = st.checkbox("Exclude the same credited artist list", help="This matches the complete artist credit; collaborations may still include the same artist.")
            count = st.slider("Number of recommendations", 3, 20, 8)
        recommendations = recommend_tracks(position, tracks, scaled_tracks, alpha=alpha, n=count, exclude_same_artist=exclude_artist, min_popularity=popularity_range[0], max_popularity=popularity_range[1])
        if recommendations.empty:
            st.info("No recommendations match these filters. Widen the popularity range or include the same artist credit.")
        else:
            result = recommendations.loc[:, ["name", "artists", "popularity", "similarity", "recommendation_score"]].rename(columns={"name": "Track", "artists": "Artist credit", "popularity": "Spotify popularity"})
            if "id" in recommendations:
                result["Listen on Spotify"] = "https://open.spotify.com/track/" + recommendations["id"].astype(str)
            st.dataframe(result, hide_index=True, column_config={"similarity": st.column_config.NumberColumn("Cosine similarity", format="%.3f"), "recommendation_score": st.column_config.NumberColumn("Blended score", format="%.3f"), "Listen on Spotify": st.column_config.LinkColumn("Spotify", display_text="Open track")})
            st.caption(f"Showing {len(recommendations)} of up to {count} requested tracks. Similarity can range from −1 to 1; the blended score is a ranking score, not a percentage or a probability.")
            chosen_index = st.selectbox("Compare a recommendation with the seed", recommendations.index.tolist(), format_func=lambda i: f"{tracks.loc[i, 'name']} — {tracks.loc[i, 'artists']}")
            comparison_features = ["danceability", "energy", "acousticness", "valence"]
            comparison = pd.DataFrame({"Feature": comparison_features * 2, "Value": [seed[f] for f in comparison_features] + [tracks.loc[chosen_index, f] for f in comparison_features], "Track": ["Seed"] * 4 + ["Recommendation"] * 4})
            st.plotly_chart(px.bar(comparison, x="Feature", y="Value", color="Track", barmode="group", range_y=[0, 1], labels={"Value": "Audio feature value (0–1)"}), width="stretch", config={"displaylogo": False})
            st.caption("This comparison shows four of the six features used in ranking. Tempo and loudness also contribute after standardization. Similarity measures direction relative to the sample average, not listener preference.")

with predict:
    st.header("Popularity-model demonstration", icon=":material/auto_graph:")
    model = load_model(MODEL_PATH)
    if model is None:
        st.warning("The compact model artifact is not present. Generate it with `python scripts/prepare_demo_assets.py`; exploration and recommendations remain available.")
    else:
        with st.form("prediction_form"):
            left, right = st.columns(2)
            values: dict[str, float] = {}
            for index, feature in enumerate(PREDICTION_FEATURES):
                container, default = (left if index < 5 else right), float(tracks[feature].median())
                with container:
                    if feature == "tempo": values[feature] = st.number_input("Tempo (BPM)", 30.0, 250.0, default, 1.0)
                    elif feature == "duration_min": values[feature] = st.number_input("Duration (minutes)", 0.25, 20.0, default, 0.1)
                    elif feature == "loudness": values[feature] = st.number_input("Loudness (dB)", -60.0, 0.0, default, 0.5)
                    else: values[feature] = st.slider(feature.replace("_", " ").capitalize(), 0.0, 1.0, min(max(default, 0.0), 1.0), 0.01)
            submitted = st.form_submit_button("Estimate popularity", type="primary", icon=":material/auto_graph:")
        if submitted:
            estimate = float(np.clip(model.predict(pd.DataFrame([values], columns=PREDICTION_FEATURES))[0], 0, 100))
            st.metric("Estimated Spotify popularity", f"{estimate:.0f} / 100")
            st.caption("This regression output is conditional on the training sample and selected features. It is not a forecast of commercial success or evidence that changing a feature causes popularity.")
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            st.write(f"On a random held-out test set, predictions were off by **{metrics['mae']:.1f} points on average** (MAE). Predicting the training-set mean for every track gave an MAE of {metrics['baseline_mae']:.1f}. R² was {metrics['r2']:.3f}.")
            st.caption(f"On a separate artist-list group split, model MAE was {metrics['group_mae']:.1f} versus {metrics['group_baseline_mae']:.1f} for the mean baseline. Artist lists are grouped as whole strings, so collaborations can still share individual artists across the split.")

with foundations:
    st.header("Mathematical foundations", icon=":material/functions:")
    st.subheader("Standardization and cosine similarity")
    st.latex(r"z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}, \qquad \cos(\theta) = \frac{x^\top y}{\|x\|_2\|y\|_2}")
    st.write("Standardization converts each feature to standard-deviation units. Cosine similarity then measures the angle between two standardized song vectors. Vectors [1, 0] and [0, 1] have cosine similarity 0; identical nonzero vectors have similarity 1.")
    _, eigenvalues, explained, projection = manual_pca(scaled_tracks)
    st.subheader("PCA via eigendecomposition")
    st.latex(r"C v_k = \lambda_k v_k, \qquad Z_{\mathrm{PCA}} = ZW")
    st.write("The code computes covariance C with NumPy, finds its eigenpairs, sorts them by eigenvalue, and projects standardized observations onto the first two eigenvectors W. The ratio λₖ / Σλ is variance explained by component k.")
    variance = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(explained))], "variance explained (%)": explained * 100})
    st.plotly_chart(px.bar(variance, x="component", y="variance explained (%)", labels={"component": "Principal component"}), width="stretch", config={"displaylogo": False})
    sample_indices = np.random.default_rng(42).choice(len(tracks), size=min(3_000, len(tracks)), replace=False)
    pca_frame = pd.DataFrame({"PC1": projection[sample_indices, 0], "PC2": projection[sample_indices, 1], "Spotify popularity": tracks.iloc[sample_indices]["popularity"].to_numpy()})
    st.plotly_chart(px.scatter(pca_frame, x="PC1", y="PC2", color="Spotify popularity", opacity=0.55, labels={"PC1": "First principal component", "PC2": "Second principal component"}), width="stretch", config={"displaylogo": False})

with about:
    st.header("About the project", icon=":material/article:")
    st.write("This project uses Spotify track metadata to explore audio features, compare songs, and estimate popularity. Trends use a random sample of 20,000 cleaned records; recommendations use a separate sample enriched with popular tracks.")
    st.subheader("Scope and limitations")
    st.markdown("- The demo is a reproducible sample, not the complete Spotify catalog.\n- Popularity labels are observational and can change.\n- A Random Forest models associations, not causation.\n- Content-based recommendations omit social and contextual listening signals.")
    st.subheader("Repository")
    st.markdown(f"[View the GitHub repository]({GITHUB_URL}) (currently private).")
    st.subheader("References and data notes")
    st.markdown("- Spotify Web API [audio-feature documentation](https://developer.spotify.com/documentation/web-api/reference/get-audio-features).\n- scikit-learn [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), and [cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).\n- Jolliffe & Cadima (2016), [Principal component analysis: a review](https://doi.org/10.1098/rsta.2015.0202).\n\nThe data is derived from the Spotify Tracks Dataset on Kaggle, published by Yamac Eren Ay. Spotify popularity is a platform-specific score, not a measure of artistic quality.")
