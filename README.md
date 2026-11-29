# Spotify Audio Lab

An interactive Streamlit portfolio project that explores Spotify audio features, produces content-based recommendations, visualizes principal components, and demonstrates a Random Forest popularity-regression workflow.

> **Live application:** to be added after deployment. The [GitHub repository](https://github.com/srinjayisaha/spotify-popularity-analysis) is currently private.

## Motivation

Music metadata offers a compact example of common data-science tasks: data cleaning, scale-sensitive distance calculations, supervised learning, dimensionality reduction, and careful interpretation of observational data. This project emphasizes the assumptions behind each step rather than treating a prediction as a fact.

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

`scripts/prepare_demo_assets.py` cleans the local source, creates a deterministic 12,000-row demo sample, fits a compact 80-tree Random Forest on a 75,000-row sample with `random_state=42`, and writes held-out MAE and R² to `models/model_metrics.json`. This makes the published app self-contained without publishing the 3.1 GB legacy model artifact.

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
python scripts/prepare_demo_assets.py  # requires local tracks.csv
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
- Add application tests with `streamlit.testing.v1.AppTest` after generated assets are present.

## Academic references

- Jolliffe, I. T., & Cadima, J. (2016). *Principal component analysis: a review and recent developments*. Philosophical Transactions of the Royal Society A, 374(2065). https://doi.org/10.1098/rsta.2015.0202
- scikit-learn documentation: [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), and [cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).

## Development tools and AI assistance

The project direction, review, and final claims remain the project owner's responsibility. AI assistance was used for code organization, testing scaffolding, documentation structure, and interface wording. Before discussing this project in an interview, the owner should be able to explain the train/test split, MAE/R², scaling, cosine similarity, PCA eigendecomposition, and why none of these methods demonstrates causality.
