import numpy as np
import pandas as pd
import pytest

from spotify_audio_lab.core import diversity_score, manual_pca, prepare_tracks, recommend_tracks, standardize_features
from spotify_audio_lab.presentation import feature_visual


def tracks() -> pd.DataFrame:
    return pd.DataFrame({
        "name": ["A", "B", "C", "A"], "artists": ["x", "y", "z", "x"],
        "popularity": [80, 60, 40, 80], "duration_ms": [180000, 200000, 220000, 180000],
        "release_date": ["2020-01-01", "bad", "2018", "2020-01-01"],
        "danceability": [.8, .7, .1, .8], "energy": [.8, .7, .1, .8],
        "acousticness": [.1, .2, .9, .1], "valence": [.7, .6, .1, .7],
        "tempo": [120, 118, 70, 120], "loudness": [-5, -6, -20, -5],
        "speechiness": [.1, .1, .2, .1], "instrumentalness": [0, 0, .8, 0], "liveness": [.2, .2, .1, .2],
    })


def test_illustrative_meters_follow_values() -> None:
    assert feature_visual("danceability", 0.1) != feature_visual("danceability", 0.9)
    assert feature_visual("valence", 0.1) != feature_visual("valence", 0.9)
    assert "not a measured audio signal" in feature_visual("energy", 0.5)


def test_prepare_tracks_removes_duplicate_and_derives_duration() -> None:
    result = prepare_tracks(tracks())
    assert len(result) == 3
    assert result.loc[0, "duration_min"] == 3
    assert np.isnan(result.loc[1, "year"])


def test_recommendations_exclude_selected_and_are_ranked() -> None:
    data = prepare_tracks(tracks())
    scaled = standardize_features(data)
    result = recommend_tracks(0, data, scaled, alpha=1, n=2)
    assert "A" not in result["name"].tolist()
    assert result["recommendation_score"].is_monotonic_decreasing


def test_invalid_recommendation_inputs_are_rejected() -> None:
    data = prepare_tracks(tracks())
    with pytest.raises(ValueError):
        recommend_tracks(0, data, standardize_features(data), alpha=1.1)


def test_recommendation_filters_and_empty_result() -> None:
    data = prepare_tracks(tracks())
    scaled = standardize_features(data)
    result = recommend_tracks(0, data, scaled, alpha=0, min_popularity=50, max_popularity=70)
    assert result["name"].tolist() == ["B"]
    assert recommend_tracks(0, data, scaled, min_popularity=90).empty
    data.loc[1, "artists"] = data.loc[0, "artists"]
    assert "B" not in recommend_tracks(0, data, scaled, exclude_same_artist=True)["name"].tolist()
    with pytest.raises(ValueError):
        recommend_tracks(0, data, scaled, min_popularity=80, max_popularity=20)


def test_recommendations_with_non_default_index_are_rejected() -> None:
    data = prepare_tracks(tracks())
    scaled = standardize_features(data)
    data.index = [10, 20, 30]
    with pytest.raises(ValueError, match="positional index"):
        recommend_tracks(0, data, scaled)


def test_diversity_and_pca_known_properties() -> None:
    matrix = np.array([[1., 0.], [0., 1.], [1., 0.]])
    assert diversity_score([0], matrix) == 0
    assert diversity_score([0, 1], matrix) == pytest.approx(1)
    _, eigenvalues, explained, projection = manual_pca(matrix)
    assert eigenvalues[0] >= eigenvalues[1]
    assert explained.sum() == pytest.approx(1)
    assert projection.shape == (3, 2)
