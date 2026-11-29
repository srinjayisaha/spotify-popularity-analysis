"""Create portable, reproducible demo assets from the original local dataset.

Run from the repository root after obtaining tracks.csv. The raw file stays local;
this script creates a small representative sample and a compact demonstrator model.
"""

from __future__ import annotations

from pathlib import Path
import sys
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import train_test_split, GroupShuffleSplit

from spotify_audio_lab.core import PREDICTION_FEATURES, prepare_tracks
RAW_PATH = ROOT / "tracks.csv"
DEMO_PATH = ROOT / "data" / "demo_tracks.csv"
ANALYSIS_PATH = ROOT / "data" / "analysis_tracks.csv"
MODEL_PATH = ROOT / "models" / "popularity_rf.joblib"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
RANDOM_STATE = 42


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError("tracks.csv is required locally; see README for data instructions.")
    raw = pd.read_csv(RAW_PATH)
    cleaned = prepare_tracks(raw)
    modeling = cleaned.dropna(subset=PREDICTION_FEATURES + ("popularity",))
    modeling = modeling.sample(n=min(75_000, len(modeling)), random_state=RANDOM_STATE)
    train, test = train_test_split(modeling, test_size=0.2, random_state=RANDOM_STATE)
    model = RandomForestRegressor(
        n_estimators=80, max_depth=14, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(train.loc[:, PREDICTION_FEATURES], train["popularity"])
    prediction = model.predict(test.loc[:, PREDICTION_FEATURES])
    baseline = DummyRegressor(strategy="mean").fit(train.loc[:, PREDICTION_FEATURES], train["popularity"])
    baseline_prediction = baseline.predict(test.loc[:, PREDICTION_FEATURES])
    # Groups use the complete artist-list string; collaborators appearing in different
    # combinations can still cross the split, so this is not a strict artist holdout.
    group_train_idx, group_test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE).split(modeling, groups=modeling["artists"]))
    group_train, group_test = modeling.iloc[group_train_idx], modeling.iloc[group_test_idx]
    group_model = RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)
    group_model.fit(group_train.loc[:, PREDICTION_FEATURES], group_train["popularity"])
    group_prediction = group_model.predict(group_test.loc[:, PREDICTION_FEATURES])
    group_baseline = DummyRegressor(strategy="mean").fit(group_train.loc[:, PREDICTION_FEATURES], group_train["popularity"])
    group_baseline_prediction = group_baseline.predict(group_test.loc[:, PREDICTION_FEATURES])
    DEMO_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    # Representative, reproducible app sample; retain highly popular tracks for selector usability.
    featured = cleaned.nlargest(2_000, "popularity")
    remainder = cleaned.drop(featured.index).sample(n=10_000, random_state=RANDOM_STATE)
    pd.concat([featured, remainder]).sort_values("name").to_csv(DEMO_PATH, index=False)
    cleaned.sample(n=min(20_000, len(cleaned)), random_state=RANDOM_STATE).to_csv(ANALYSIS_PATH, index=False)
    joblib.dump(model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps({
        "training_rows": len(train), "test_rows": len(test),
        "mae": mean_absolute_error(test["popularity"], prediction), "r2": r2_score(test["popularity"], prediction),
        "baseline_mae": mean_absolute_error(test["popularity"], baseline_prediction),
        "group_training_rows": len(group_train), "group_test_rows": len(group_test),
        "group_mae": mean_absolute_error(group_test["popularity"], group_prediction),
        "group_r2": r2_score(group_test["popularity"], group_prediction),
        "group_baseline_mae": mean_absolute_error(group_test["popularity"], group_baseline_prediction),
        "random_state": RANDOM_STATE,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
