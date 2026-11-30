# Spotify Popularity Lab

How much can a song's audio characteristics tell us about its recorded Spotify popularity? This project explores that question through a research notebook and a Streamlit app. The app combines track discovery, a five-round guessing game, and an interactive Random Forest prediction studio.

![Prediction Studio with audio feature controls](docs/images/prediction-studio.png)

The prediction studio uses the saved model to estimate a historical popularity score and lets visitors vary one feature while holding the others fixed. Those changes show the model's behavior, not a causal effect or a probability of commercial success.

## What the project contains

- **Research:** trends, feature relationships, and PCA on a 20,000-track random sample of the cleaned source.
- **Prediction:** an 80-tree Random Forest using ten audio and duration features, with an interactive what-if analysis.
- **Discovery:** recommendations using cosine similarity on six standardized features, optionally blended with recorded popularity.
- **Play:** compare guesses with the model across five tracks. The game is illustrative: its tracks are not verified as held-out observations.
- **Methodology:** explanations and interactive examples of standardization, covariance, PCA, regression, evaluation, and cosine similarity.

## Model and evaluation

The deployed model was fitted on 60,000 tracks and evaluated on a random held-out set of 15,000 tracks from a 75,000-track modeling sample. Its saved results are:

| Evaluation | Random Forest MAE | Mean baseline MAE | Random Forest R² |
| --- | ---: | ---: | ---: |
| Random held-out split | 11.85 | 15.25 | 0.336 |
| Artist-list group split | 11.94 | 15.09 | 0.319 |

MAE is measured in popularity points. The artist-list split groups complete artist credits; individual collaborators can still appear in both sets. Neither split establishes accuracy for future releases or entirely unfamiliar artists. The original notebook also contains a separate 100-tree model and model comparisons; its results are not the deployed model's results.

The forest expects `danceability`, `energy`, `acousticness`, `valence`, `tempo`, `duration_min`, `speechiness`, `instrumentalness`, `liveness`, and `loudness`, in that order. It uses raw numeric values without a separate scaler. The app checks the saved model's feature names and order before prediction. Standardization is used separately for recommendations and PCA.

Popularity can change over time and depends on factors beyond the audio features, such as artist recognition, release timing, promotion, and listener behavior. The model estimates scores observed in the source dataset; it does not explain why a track became popular.

## Data and reuse

The source is the [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-600k-tracks), published by Yamac Eren Ay. The raw `tracks.csv` and `artists.csv` files are not committed. To regenerate the compact assets, obtain the original dataset from Kaggle, place `tracks.csv` in the repository root, and run `python scripts/prepare_demo_assets.py`.

The included analysis sample has 20,000 cleaned tracks. The separate 12,000-track recommendation catalog is enriched with popular tracks and should not be treated as a representative sample. The preparation script creates these samples and the compact model with `random_state=42`.

**Rights are unresolved:** the accessible dataset page did not expose a license that could be independently verified. Spotify's current [Developer Policy](https://developer.spotify.com/policy) restricts training models on Spotify Content; whether and how it applies to this historical third-party dataset needs review. Do not assume permission to redistribute the derived samples or model or to deploy this project publicly. No license has yet been selected for this repository's original code.

## Run locally

The included model was built and tested with Python 3.14. Only load joblib artifacts from trusted sources: deserialization can execute code.

```bash
python3.14 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q
streamlit run app.py
```

The included compact data and model are enough to run the app; generating them again is optional and requires the raw track file. No API credentials are required. Album artwork uses optional cached Spotify oEmbed lookups, with a fallback when unavailable.

## Repository structure

```text
app.py                          Streamlit entry point and discovery/game views
src/spotify_audio_lab/core.py   Cleaning, similarity, recommendations, and PCA
src/spotify_audio_lab/presentation.py  Studio, research, and methodology views
spotify_analysis.ipynb          Original research notebook
scripts/prepare_demo_assets.py  Reproducible asset preparation and evaluation
data/                           Compact analysis and recommendation samples
models/                         Compact forest and saved evaluation metrics
tests/                          Numerical and Streamlit interaction tests
docs/images/                    Screenshot of the running app
```

## Deploying

After resolving the data and model-use rights, deploy the existing repository on [Streamlit Community Cloud](https://share.streamlit.io/). Select the `main` branch and `app.py`, and choose Python 3.14 under Advanced settings. No secrets are required. The app can be made public in its sharing settings while the GitHub repository remains private; notebook links to GitHub will still require repository access.

## References

- Jolliffe, I. T., & Cadima, J. (2016). [Principal component analysis: a review and recent developments](https://doi.org/10.1098/rsta.2015.0202).
- scikit-learn documentation: [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), and [cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).
