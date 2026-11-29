"""Pure, testable computations used by the Spotify Audio Lab interface."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


RECOMMENDATION_FEATURES = (
    "danceability", "energy", "acousticness", "valence", "tempo", "loudness",
)
PREDICTION_FEATURES = (
    "danceability", "energy", "acousticness", "valence", "tempo", "duration_min",
    "speechiness", "instrumentalness", "liveness", "loudness",
)
REQUIRED_COLUMNS = {
    "name", "artists", "popularity", "duration_ms", "release_date", *RECOMMENDATION_FEATURES,
    "speechiness", "instrumentalness", "liveness",
}


def prepare_tracks(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean Spotify track records without mutating ``frame``.

    Duplicate title/artist pairs and rows missing any required audio value are removed.
    ``release_date`` is parsed defensively; a missing or malformed year is retained as
    ``NaN`` so it affects only time-based analysis, not recommendations.
    """
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    data = frame.copy()
    data = data.dropna(subset=["name", "artists", "popularity", *RECOMMENDATION_FEATURES])
    data = data.drop_duplicates(subset=["name", "artists"], keep="first")
    data["release_date"] = pd.to_datetime(data["release_date"], errors="coerce")
    data["year"] = data["release_date"].dt.year
    data["duration_min"] = data["duration_ms"] / 60_000
    return data.reset_index(drop=True)


def standardize_features(data: pd.DataFrame, features: Sequence[str] = RECOMMENDATION_FEATURES) -> np.ndarray:
    """Return zero-mean, unit-variance audio-feature vectors in a fixed order."""
    if data.empty:
        raise ValueError("Cannot standardize an empty dataset.")
    values = data.loc[:, list(features)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains missing or non-finite values.")
    return StandardScaler().fit_transform(values)


def recommend_tracks(
    position: int, data: pd.DataFrame, scaled_data: np.ndarray, *, alpha: float = 0.8, n: int = 5,
    exclude_same_artist: bool = False, min_popularity: int = 0, max_popularity: int = 100,
) -> pd.DataFrame:
    """Rank other tracks by cosine similarity blended with normalized popularity.

    ``alpha=1`` uses audio similarity alone; ``alpha=0`` uses popularity alone.
    The selected track is never returned.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")
    if n < 1:
        raise ValueError("n must be at least 1.")
    if len(data) != len(scaled_data):
        raise ValueError("data and scaled_data must have the same number of rows.")
    if not 0 <= position < len(data):
        raise IndexError("position is outside the data.")
    if not 0 <= min_popularity <= max_popularity <= 100:
        raise ValueError("Popularity bounds must be ordered and between 0 and 100.")
    if not data.index.equals(pd.RangeIndex(len(data))):
        raise ValueError("data must have a consecutive positional index starting at zero.")
    if scaled_data.ndim != 2 or not np.isfinite(scaled_data).all():
        raise ValueError("scaled_data must be a finite two-dimensional matrix.")
    similarity = cosine_similarity(scaled_data[[position]], scaled_data)[0]
    result = data.copy()
    result["similarity"] = similarity
    result["normalized_popularity"] = result["popularity"].clip(0, 100) / 100
    result["recommendation_score"] = alpha * result["similarity"] + (1 - alpha) * result["normalized_popularity"]
    result = result.drop(index=position)
    result = result[result["popularity"].between(min_popularity, max_popularity)]
    if exclude_same_artist:
        result = result[result["artists"] != data.iloc[position]["artists"]]
    return result.nlargest(n, "recommendation_score")


def diversity_score(indices: Sequence[int], scaled_data: np.ndarray) -> float:
    """Return mean pairwise cosine distance (0 means identical vectors)."""
    if len(indices) < 2:
        return 0.0
    vectors = scaled_data[np.asarray(indices)]
    similarities = cosine_similarity(vectors)
    return float(1 - similarities[np.triu_indices(len(indices), k=1)].mean())


def manual_pca(scaled_data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PCA from a covariance eigendecomposition.

    Returns covariance, descending eigenvalues, explained-variance ratios, and the
    two-dimensional projection. This direct implementation is used for explanation;
    scikit-learn is used elsewhere for scaling and similarity.
    """
    if scaled_data.ndim != 2 or len(scaled_data) < 2:
        raise ValueError("PCA needs a two-dimensional matrix with at least two rows.")
    covariance = np.cov(scaled_data, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    explained = eigenvalues / eigenvalues.sum()
    return covariance, eigenvalues, explained, scaled_data @ eigenvectors[:, :2]
