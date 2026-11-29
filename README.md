# Spotify Audio Lab

An analysis of Spotify track metadata, with an interactive app for exploring audio features, finding similar tracks, and estimating popularity with a Random Forest.

> **Live application:** to be added after deployment. The [GitHub repository](https://github.com/srinjayisaha/spotify-popularity-analysis) is currently private.

## Motivation

The project asks two questions: which tracks have similar audio features, and how much of the variation in Spotify popularity can those features explain? It combines exploratory analysis with a recommendation method and a regression model, while keeping their limitations visible.

## Core features

- Explore mean audio characteristics by release year and popularity threshold.
- Recommend tracks using cosine similarity of six standardized audio features, with a user-controlled popularity trade-off.
- Estimate the source dataset's popularity score from ten audio features with a reproducible Random Forest workflow.
- Explain standardization, cosine similarity, covariance, eigenvectors, and PCA alongside the live calculations.

## Mathematical and statistical concepts

For feature value \(x_{ij}\), standardization is \(z_{ij}=(x_{ij}-\mu_j)/\sigma_j\). It puts tempo and loudness on comparable scales with 0–1 audio features before similarity calculations.

Cosine similarity of vectors \(x\) and \(y\) is \(x^Ty/(\|x\|_2\|y\|_2)\). Recommendations use a transparent blended score:

\[
\text{score}=\alpha\,\text{cosine similarity}+(1-\alpha)\,\frac{\text{popularity}}{100}.
\]

PCA is implemented directly with NumPy: compute covariance \(C\), solve \(Cv_k=\lambda_kv_k\), sort descending eigenvalues, then project the standardized matrix onto the first two eigenvectors. scikit-learn supplies `StandardScaler`, cosine similarity, and the Random Forest implementation.

## Data and methodology

The local source is the [Spotify Tracks Dataset](https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-600k-tracks) by Mauro Di Pietro. The raw data is deliberately not versioned: `tracks.csv` is 106 MB and source licensing/access should be reviewed before redistribution.

`scripts/prepare_demo_assets.py` cleans the local source, creates a 12,000-row demo sample (the 2,000 highest-popularity tracks plus 10,000 randomly sampled others), fits an 80-tree Random Forest on a separate 75,000-row sample with `random_state=42`, and writes held-out MAE and R² to `models/model_metrics.json`. The demo sample is deliberately enriched with popular tracks and is not representative of the full dataset, so its trends should not be generalized to the full catalog.

On the held-out random test split, the model has a mean absolute error of **11.85 popularity points** and an R² of **0.336**. These results describe this split and dataset; they do not establish performance on future releases or unfamiliar artists.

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

## Local installation and run

Requires Python 3.10+.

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

- Evaluate temporal or artist-group splits to reduce leakage risk.
- Add model cards, residual diagnostics, and confidence intervals/quantile estimates.
- Compare content-based recommendations with collaborative-filtering approaches only if appropriate interaction data is licensed and available.
- Extend the existing Streamlit smoke test to cover more interactions.

## Academic references

- Jolliffe, I. T., & Cadima, J. (2016). *Principal component analysis: a review and recent developments*. Philosophical Transactions of the Royal Society A, 374(2065). https://doi.org/10.1098/rsta.2015.0202
- scikit-learn documentation: [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), and [cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).

## Development tools and AI assistance

AI assistance was used for code organization, tests, documentation, and interface wording. Project direction, review, and interpretation remain the project owner's responsibility.
