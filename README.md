# Spotify Popularity Lab

An analysis of Spotify track metadata, with an interactive app for exploring audio features, finding similar tracks, and estimating popularity with a Random Forest.

> **Live application:** [Spotify Audio Lab](https://spotify-popularity-analysis-fh5dwtksndrtbhlnuc6oab.streamlit.app/). The [GitHub repository](https://github.com/srinjayisaha/spotify-popularity-analysis) is currently private.

## Motivation

The project asks two questions: which tracks have similar audio features, and how much of the variation in Spotify popularity can those features explain? It combines exploratory analysis with a recommendation method and a regression model, while keeping their limitations visible.

## Core features

- Explore mean audio characteristics by release year and popularity threshold.
- Search the demo catalog and recommend tracks using cosine similarity of six standardized audio features, with popularity weighting, filters, track links, and side-by-side audio comparisons.
- Estimate the source dataset's popularity score from ten audio features with a reproducible Random Forest workflow.
- Explain standardization, cosine similarity, covariance, eigenvectors, and PCA alongside live calculations, including an interactive projection.
- Compare a personal guess with the model in a five-round game and explore conditional model responses in Prediction Studio.

## Mathematical and statistical concepts

For feature value \(x_{ij}\), standardization is \(z_{ij}=(x_{ij}-\mu_j)/\sigma_j\). It puts tempo and loudness on comparable scales with 0–1 audio features before similarity calculations.

Cosine similarity of vectors \(x\) and \(y\) is \(x^Ty/(\|x\|_2\|y\|_2)\). Recommendations use a transparent blended score:

\[
\text{score}=\alpha\,\text{cosine similarity}+(1-\alpha)\,\frac{\text{popularity}}{100}.
\]

PCA is implemented directly with NumPy: compute covariance \(C\), solve \(Cv_k=\lambda_kv_k\), sort descending eigenvalues, then project the standardized matrix onto the first two eigenvectors. scikit-learn supplies `StandardScaler`, cosine similarity, and the Random Forest implementation.

## Data and methodology

The local source is the [Spotify Tracks Dataset](https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-600k-tracks), published by Yamac Eren Ay. The raw data is not versioned: `tracks.csv` is 106 MB. The dataset's license and Spotify's applicable terms could not be independently verified from the accessible source page; confirm rights to redistribute the derived samples and model before making this repository or app public.

Download the original dataset from the Kaggle page and place `tracks.csv` in the repository root to regenerate the compact assets. The accessible Kaggle page did not expose a verifiable license. Spotify's current [Developer Terms](https://developer.spotify.com/terms) restrict using Spotify Content to train or ingest into machine-learning models; whether those terms apply to this historical third-party dataset requires review. Do not assume that a Kaggle download grants redistribution or model-use rights; resolve this before public deployment.

`scripts/prepare_demo_assets.py` cleans the local source and creates two samples: 20,000 randomly selected tracks for trend analysis and 12,000 tracks for recommendations (the 2,000 highest-popularity tracks plus 10,000 randomly sampled others). It fits an 80-tree Random Forest on a 75,000-row sample with `random_state=42`, and saves held-out metrics. The random analysis sample represents the cleaned source, not all music; the recommendation sample is enriched with popular tracks.

On the held-out random test split, the model has a mean absolute error of **11.85 popularity points** and an R² of **0.336**, compared with **15.25 MAE** for a training-mean baseline. On an artist-list group split, MAE is **11.94** versus **15.09** for the baseline, with R² **0.319**. Groups are complete artist-list strings, so an individual artist in different collaborations can appear on both sides. Neither split establishes performance on future releases or wholly unfamiliar artists.

The model estimates the popularity values observed in this dataset. It does **not** predict commercial success, establish causality, or incorporate lyrics, release date effects, playlisting, audience, artist history, or marketing.

## Architecture

```text
app.py                         Streamlit interface
src/spotify_audio_lab/core.py  Pure preprocessing, recommendation, and PCA functions
scripts/prepare_demo_assets.py Reproducible demo-data and model build
tests/test_core.py             Unit tests for numerical logic
data/demo_tracks.csv           Generated, compact deployment data
models/popularity_rf.joblib    Generated, compact deployment model
```

`app.py` is the single deployment entry point. It combines the exploratory analysis, content-based recommendation experience, and Random Forest prediction demonstration using the compact generated assets. `consumerapp.py` is a legacy, raw-data recommender prototype retained locally; it is not a deployment target and is excluded from version control. `site-recommender/` is a separate static prototype, not part of the Streamlit deployment.

### Model contract and validation

The deployed `models/popularity_rf.joblib` is the compact 80-tree Random Forest created by `scripts/prepare_demo_assets.py`, not the legacy root-level `spotify_popularity_rf.joblib`. It expects these ten numeric columns in this order: `danceability`, `energy`, `acousticness`, `valence`, `tempo`, `duration_min`, `speechiness`, `instrumentalness`, `liveness`, and `loudness`. The Streamlit app checks the saved model's feature names before generating an estimate. No scaler or encoder is used in this regression pipeline because the saved model is a tree ensemble operating on these raw numeric inputs; recommendation standardization is separate and uses only six audio features.

The preparation script avoids direct target leakage by excluding popularity from the predictors and evaluates on a held-out split. Its random row split can still place highly related tracks in train and test, so it also reports an artist-list group split. The group is the full credited-artist string rather than an individual artist identifier; collaborations can therefore still cross that boundary. The notebook includes earlier exploratory/model-comparison work and is preserved as the research record; the app labels those separate results distinctly from the deployed model's metrics.

## Local installation and run

Use Python 3.14 for the pinned environment used to build the included model. The model artifact should be loaded only from a trusted source; joblib files can execute code when deserialized.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/prepare_demo_assets.py  # optional: regenerate assets; requires local tracks.csv
PYTHONPATH=src pytest -q
PYTHONPATH=src streamlit run app.py
```

## Testing and validation

`tests/test_core.py` checks duplicate removal and derived duration, recommendation ordering and boundary validation, single-item diversity, and PCA invariants (descending eigenvalues, explained variance summing to one, and projection shape). Run `PYTHONPATH=src pytest -q` before each release.

## Deploying to Streamlit Community Cloud

1. Create a GitHub repository while keeping it private; do not upload raw `tracks.csv`, `artists.csv`, `dict_artists.json`, or the 3.1 GB legacy model.
2. Run `python scripts/prepare_demo_assets.py` locally and verify that `data/demo_tracks.csv`, `models/popularity_rf.joblib`, and `models/model_metrics.json` are small enough for GitHub.
3. Commit the source, generated demo assets, tests, and `requirements.txt`.
4. In Streamlit Community Cloud, select the repository, branch, and `app.py` as the entry point. No secrets are required.
5. Copy the resulting public URL into this README; take actual screenshots after the app is live.

## Limitations and future work

- Evaluate a chronological split and a stricter individual-artist split to reduce leakage risk.
- Add model cards, residual diagnostics, and confidence intervals/quantile estimates.
- Compare content-based recommendations with collaborative-filtering approaches only if appropriate interaction data is licensed and available.
- Extend the existing Streamlit smoke test to cover more interactions.

## Academic references

- Jolliffe, I. T., & Cadima, J. (2016). *Principal component analysis: a review and recent developments*. Philosophical Transactions of the Royal Society A, 374(2065). https://doi.org/10.1098/rsta.2015.0202
- scikit-learn documentation: [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), and [cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).
