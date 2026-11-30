"""Guided studio and research views, backed by the project's existing assets."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import StandardScaler

from spotify_audio_lab.core import PREDICTION_FEATURES, RECOMMENDATION_FEATURES

GREEN = "#1ED760"
PROFILE = ["danceability", "energy", "valence", "acousticness", "instrumentalness"]
HELP = {
    "danceability": "How suitable the track is for dancing, based on rhythm and beat.",
    "energy": "Perceived intensity and activity.", "tempo": "Estimated speed in beats per minute.",
    "loudness": "Overall loudness in decibels.", "valence": "Musical positiveness, from low to high.",
    "acousticness": "Confidence that a track is acoustic.", "instrumentalness": "Estimated likelihood of no vocals.",
    "speechiness": "Presence of spoken words.", "liveness": "Likelihood of a live audience.",
    "duration_min": "Track duration in minutes.",
}
BOUNDS = {"tempo": (30., 250.), "loudness": (-60., 0.), "duration_min": (.25, 20.)}


def studio(tracks, load_tracks, load_model, scale_catalog, chart, artist_name, root):
    st.title("Prediction Studio")
    st.caption("01 CREATE  →  02 PREDICT  →  03 EXPERIMENT")
    try:
        model = load_model()
        reference = load_tracks("analysis_tracks.csv")
    except (OSError, ValueError, ImportError, TypeError) as error:
        st.error(f"The model or reference sample is unavailable: {error}")
        return
    eligible = tracks.dropna(subset=list(PREDICTION_FEATURES))
    presets = {"Custom": None, "Dance-oriented": ("danceability", False), "High-energy": ("energy", False), "Acoustic": ("acousticness", False), "Mellow": ("energy", True)}
    st.subheader("What kind of song are you creating?")
    preset = st.selectbox("Choose a starting sound", list(presets), help="Presets use actual observations from the demo catalog.")
    spec = presets[preset]
    source = None if spec is None else eligible.sort_values(spec[0], ascending=spec[1]).iloc[0]
    if source is not None:
        st.caption(f"Starting values from {source['name']} — {artist_name(source['artists'])}. Values outside the controls are clipped.")
    else:
        st.caption("Start with medians from the random analysis sample and adjust them to make your own profile.")
    st.subheader("01 / Create your audio profile")
    with st.form("prediction_form"):
        values = {}
        def control(feature):
            raw = float(reference[feature].median() if source is None else source[feature])
            lo, hi = BOUNDS.get(feature, (0., 1.))
            default = float(np.clip(raw, lo, hi))
            label = {"tempo": "Tempo (BPM)", "loudness": "Loudness (dB)", "duration_min": "Duration (minutes)"}.get(feature, feature.capitalize())
            values[feature] = st.slider(label, lo, hi, default, .01 if feature not in BOUNDS else (.1 if feature == "duration_min" else .5), key=f"{preset}_{feature}", help=HELP[feature])
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Rhythm**")
            control("danceability"); control("tempo")
            st.markdown("**Intensity**")
            control("energy"); control("loudness")
        with right:
            st.markdown("**Mood**")
            control("valence")
            st.markdown("**Texture**")
            control("acousticness"); control("instrumentalness")
        with st.expander("Advanced controls"):
            st.caption("These remaining model inputs have sensible defaults; adjust them if you wish.")
            for f in ("speechiness", "liveness", "duration_min"): control(f)
        submitted = st.form_submit_button("Generate prediction", type="primary")
    if submitted:
        st.session_state.studio_values = values.copy()
        for key in list(st.session_state):
            if key.startswith("whatif_"):
                del st.session_state[key]
    if "studio_values" not in st.session_state:
        st.caption("Next: generate a prediction, then explore how changing one characteristic affects it.")
        return
    baseline = st.session_state.studio_values
    predict = lambda d: float(model.predict(pd.DataFrame([d], columns=PREDICTION_FEATURES))[0])
    original = predict(baseline)
    st.subheader("02 / Understand your prediction")
    a, b = st.columns(2)
    a.metric("Estimated Spotify popularity", f"{original:.1f} / 100")
    b.metric("Recorded popularity median", f"{reference['popularity'].median():.0f} / 100")
    percentile = (reference.popularity < original).mean() * 100
    st.caption(f"The estimate is higher than {percentile:.0f}% of recorded scores in the {len(reference):,}-track random analysis sample. This compares a prediction to observations, not a probability or confidence interval.")
    comp = pd.DataFrame([{"Feature": f.capitalize(), "Value": val, "Profile": label} for f in PROFILE for label, val in [("Your profile", baseline[f]), ("Sample median", reference[f].median())]])
    chart(px.bar(comp, x="Value", y="Feature", color="Profile", orientation="h", barmode="group", range_x=[0, 1], color_discrete_sequence=[GREEN, "#8D9BA6"], title="Your profile and the sample median"), 290)
    st.caption("This estimates a historical dataset score, not future success. Held-out MAE is about 11.8 points; no prediction interval is available.")
    st.subheader("03 / What would happen if you changed the sound?")
    st.write("This experiment shows how the model responds when one feature changes and the others remain fixed. It does not establish that changing this feature would cause a song to become more popular.")
    feature = st.selectbox("Choose one characteristic", list(PREDICTION_FEATURES), format_func=lambda f: f.replace("_", " ").capitalize())
    data = reference[feature].dropna()
    lo, hi = (0., 1.) if feature not in BOUNDS else (float(data.min()), float(data.max()))
    lo, hi = min(lo, baseline[feature]), max(hi, baseline[feature])
    current = float(baseline[feature]); key = f"whatif_{feature}"
    if st.button("Reset to original profile"):
        st.session_state[key] = current
    modified_value = st.slider(f"Modified {feature.replace('_', ' ')}", float(lo), float(hi), current, key=key, format="%.3f")
    modified = baseline.copy(); modified[feature] = modified_value
    changed = predict(modified)
    a, b, c = st.columns(3)
    a.metric("Profile A · original", f"{original:.1f}")
    b.metric("Profile B · modified", f"{changed:.1f}")
    c.metric("Predicted difference", f"{changed - original:+.1f}")
    st.caption(f"{feature.replace('_', ' ').capitalize()}: {current:.3f} → {modified_value:.3f}; all other inputs are unchanged. Unusual combinations of characteristics may not occur in real tracks.")
    grid = np.unique(np.r_[np.linspace(lo, hi, 101), current, modified_value])
    scenarios = pd.DataFrame([baseline] * len(grid), columns=PREDICTION_FEATURES); scenarios[feature] = grid
    curve = pd.DataFrame({"Feature value": grid, "Predicted popularity": model.predict(scenarios)})
    fig = px.line(curve, x="Feature value", y="Predicted popularity", color_discrete_sequence=[GREEN], title="Model response with other inputs fixed")
    fig.update_traces(line_shape="hv")
    fig.add_scatter(x=[current, modified_value], y=[original, changed], mode="markers", text=["Profile A", "Profile B"], marker=dict(size=11, color=["#F5F5F5", GREEN]), name="Profiles A and B")
    fig.update_yaxes(range=[0, 100]); chart(fig)
    with st.expander("Compare all profile values"):
        st.dataframe(pd.DataFrame({"Profile A": baseline, "Profile B": modified, "Difference": {f: modified[f] - baseline[f] for f in PREDICTION_FEATURES}}))


def research(tracks, load_tracks, load_model, scale_catalog, chart, artist_name, root):
    st.title("How much can the sound of a song tell us about its popularity?")
    st.write("An investigation of Spotify audio features, historical patterns, and prediction.")
    try:
        data = load_tracks("analysis_tracks.csv")
        metrics = json.loads((root / "models/model_metrics.json").read_text())
    except (OSError, ValueError) as error:
        st.error(f"Research assets could not be loaded: {error}"); return
    st.caption(f"The source tracks file has 586,672 records. This page explores a random sample of {len(data):,} cleaned tracks; each row represents a track. Popularity is a recorded 0–100 Spotify score, not a measure of artistic quality.")
    chapters = ["The dataset", "Music over time", "Relationships in sound", "Reducing complexity", "Predicting popularity", "What is missing"]
    section = st.selectbox("Research chapters", chapters)
    if section == chapters[0]:
        st.header("01 / Understanding the dataset")
        st.write("The notebook studies danceability, energy, acousticness, valence and duration. The modeling workflow adds tempo, loudness, speechiness, instrumentalness and liveness.")
        counts = data.groupby("popularity").size().reset_index(name="Tracks")
        chart(px.bar(counts, x="popularity", y="Tracks", color_discrete_sequence=[GREEN], labels={"popularity": "Recorded popularity (0–100)"}, title="Popularity in the analysis sample"))
        st.write(f"The sample median is **{data.popularity.median():.0f}**; {int((data.popularity == 0).sum()):,} of {len(data):,} tracks have a recorded score of zero.")
        st.caption("Preparation removes duplicate title–artist pairs and records missing key audio values; date parsing can leave years missing. A historical catalog is not a representative sample of all music or current listening.")
    elif section == chapters[1]:
        st.header("02 / How has music changed over time?")
        feature = st.selectbox("Audio characteristic", ["danceability", "energy", "acousticness", "valence"], format_func=str.capitalize)
        threshold = st.slider("Popular-track threshold", 0, 100, 70)
        dated = data[data.year.notna()].copy(); dated["Decade"] = (dated.year // 10 * 10).astype(int)
        groups = []
        for label, subset in [("All tracks", dated), (f"Popularity ≥ {threshold}", dated[dated.popularity >= threshold])]:
            frame = subset.groupby("Decade", as_index=False).agg(Mean=(feature, "mean"), Tracks=(feature, "count")); frame["Group"] = label; groups.append(frame)
        trend = pd.concat(groups)
        chart(px.line(trend, x="Decade", y="Mean", color="Group", markers=True, hover_data=["Tracks"], color_discrete_sequence=["#A1A9A2", GREEN], title=f"Mean {feature} by release decade"))
        st.caption("Hover for counts. The popular subset is included in all tracks. Small groups and changing catalog composition can make apparent trends unstable; this is not a complete history of music.")
    elif section == chapters[2]:
        st.header("03 / Which characteristics move together?")
        corr = data[list(RECOMMENDATION_FEATURES)].corr()
        chart(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu", title="Pearson correlations in the analysis sample"), 430)
        st.write(f"Energy and acousticness have a correlation of **{corr.loc['energy', 'acousticness']:.2f}** in this sample. A negative value means they tend to move in opposite directions; it does not establish causation.")
        st.caption("Correlated inputs complicate interpretation of regression coefficients and motivate examining lower-dimensional structure.")
    elif section == chapters[3]:
        st.header("04 / Can we reduce the complexity of sound?")
        z = StandardScaler().fit_transform(data.loc[:, list(RECOMMENDATION_FEATURES)])
        cov = np.cov(z, rowvar=False); vals, vecs = np.linalg.eigh(cov); order = np.argsort(vals)[::-1]; vals, vecs = vals[order], vecs[:, order]; ratio = vals / vals.sum()
        variance = pd.DataFrame({"Component": [f"PC{i+1}" for i in range(len(vals))], "Explained (%)": ratio*100, "Cumulative (%)": np.cumsum(ratio)*100})
        chart(px.bar(variance, x="Component", y="Explained (%)", hover_data=["Cumulative (%)"], color_discrete_sequence=[GREEN], title="Variance explained by principal component"))
        st.write(f"The first two components retain **{ratio[:2].sum()*100:.1f}%** of standardized feature variance in this sample. Retaining variance does not guarantee retaining information useful for predicting popularity.")
        loadings = pd.DataFrame({"Feature": RECOMMENDATION_FEATURES, "PC1": vecs[:, 0], "PC2": vecs[:, 1]})
        with st.expander("View component directions and projection"):
            chart(px.bar(loadings.melt(id_vars="Feature", var_name="Component", value_name="Loading"), x="Feature", y="Loading", color="Component", barmode="group", title="Component directions (signs are arbitrary)"))
            projected = z @ vecs[:, :2]; n = min(2000, len(data))
            chart(px.scatter(x=projected[:n,0], y=projected[:n,1], labels={"x":"PC1", "y":"PC2"}, opacity=.45, color_discrete_sequence=[GREEN], title="First 2,000 sampled tracks"))
        st.caption("PCA here is exploratory and is not part of the deployed prediction model.")
    elif section == chapters[4]:
        st.header("05 / What predicts popularity?")
        st.write("On the deployed model's random held-out test, the 80-tree forest improves on predicting the training mean for every track.")
        a,b,c = st.columns(3); a.metric("Forest MAE", f"{metrics['mae']:.2f}"); b.metric("Baseline MAE", f"{metrics['baseline_mae']:.2f}"); c.metric("Forest R²", f"{metrics['r2']:.3f}")
        st.caption(f"Held-out observations: {metrics['test_rows']:,}; training observations: {metrics['training_rows']:,}. MAE is in popularity points. R² describes improvement over the test-set mean reference, not a causal explanation.")
        with st.expander("Compare the notebook's separate experiment"):
            st.write("The notebook's stored outputs compare models on the same held-out split of its larger dataset. These are separate fits from the deployed 80-tree model.")
            notebook = pd.DataFrame({"Model": ["Training-mean baseline", "Linear regression", "Ridge regression", "Random Forest (100 trees)"], "MAE": [15.183359, 13.175867, 13.175869, 11.606484], "RMSE": [18.303252, 16.236627, 16.236627, 14.719218], "R²": [-0.000003, 0.213069, 0.213069, 0.353283]})
            st.dataframe(notebook, hide_index=True, column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("MAE", "RMSE", "R²")})
            st.caption("Values are transcribed from the saved output of notebook cell 132, not results for the deployed model.")
        st.caption("Individual held-out predictions and deployed-model RMSE were not saved with the artifact, so residual plots and a same-split linear comparison are not shown.")
    else:
        st.header("06 / What can the model not explain?")
        st.write("Artist recognition, promotion, playlist placement, release timing and audience behavior may matter but are not modeled. Popularity changes over time, and the catalog is not a random sample of all music.")
        st.write("A useful next question: how well does the model predict later releases or tracks by entirely unseen artists? The existing artist-list split does not prevent individual collaborators crossing the split.")
    st.markdown("[Read the original notebook](https://github.com/srinjayisaha/spotify-popularity-analysis/blob/main/spotify_analysis.ipynb) · Repository access may be private.")


def methodology(tracks, load_tracks, load_model, scale_catalog, chart, artist_name, root):
    st.title("Methodology")
    st.write("How the measurements become a model — and what the mathematics tells us.")
    st.caption("DATA → STANDARDIZATION → COVARIANCE → PCA → REGRESSION → EVALUATION")
    modules = ["Data preparation", "Standardization", "Covariance", "Principal components", "Linear regression", "Random forest", "Evaluation", "Recommendation mathematics", "Sensitivity and interpretation"]
    module = st.selectbox("Explore a method", modules)
    features = list(RECOMMENDATION_FEATURES)
    if module == modules[0]:
        st.header("From records to feature vectors")
        st.write("The preparation script removes duplicate title–artist pairs and rows missing key audio values, parses dates and converts duration from milliseconds to minutes. The prediction target is the existing popularity score; it is excluded from the ten predictors.")
        st.dataframe(tracks.loc[:2, ["name", "duration_ms", "duration_min", "danceability", "energy", "popularity"]], hide_index=True)
        st.caption("The 75,000-track modeling sample is split 80/20. The model uses raw numeric values; model inputs missing any prediction feature are dropped. This prevents direct target inclusion, but related recordings can cross the random split.")
    elif module == modules[1]:
        st.header("Putting features on comparable scales")
        st.latex(r"z_{ij} = \frac{x_{ij}-\mu_j}{\sigma_j}")
        st.write("For feature j, subtract the catalog mean μ and divide by its standard deviation σ. Without this, tempo in BPM can dominate danceability on a 0–1 scale. Standardization supports cosine similarity and PCA; the forest uses unscaled values.")
        sample = tracks.loc[:2, features]; z = StandardScaler().fit_transform(tracks[features])
        st.dataframe(pd.concat({"Raw": sample.reset_index(drop=True), "Standardized": pd.DataFrame(z[:3], columns=features)}, axis=1))
        st.caption("The recommendation sample supplies its own means and scales; this example is not the prediction model's training preprocessing.")
    elif module == modules[2]:
        st.header("Covariance as a matrix")
        z = scale_catalog(tracks); cov = np.cov(z, rowvar=False)
        st.latex(r"Z\in\mathbb{R}^{n\times p},\qquad C=\frac{Z^\top Z}{n-1}")
        st.write(f"Here Z has {len(tracks):,} rows (tracks) and {len(features)} columns (features). C is symmetric because covariance is unchanged when the two features are swapped. Its diagonal holds variances; off-diagonal entries describe joint variation.")
        st.dataframe(pd.DataFrame(cov, index=features, columns=features))
        st.caption("Computed from the deployed recommendation sample; the notebook also performs this calculation on its own recommendation data.")
    elif module == modules[3]:
        st.header("Principal components")
        st.subheader("Finding the direction of greatest variance")
        st.write("Energy and acousticness vary together. Rotate a line through their standardized values to see how much of their combined variation a single direction captures.")
        pair = StandardScaler().fit_transform(tracks[["energy", "acousticness"]])
        pair_cov = np.cov(pair, rowvar=False)
        angle = st.slider("Projection direction (degrees)", 0, 180, 135, help="The angle is measured counterclockwise from the energy axis.")
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        captured = float(direction @ pair_cov @ direction / np.trace(pair_cov))
        subset = pair[np.random.default_rng(42).choice(len(pair), size=min(700, len(pair)), replace=False)]
        plot = px.scatter(x=subset[:, 0], y=subset[:, 1], opacity=.45, color_discrete_sequence=[GREEN], labels={"x": "Energy (standardized)", "y": "Acousticness (standardized)"}, title="A projection direction in audio-feature space")
        extent = 3.5
        plot.add_scatter(x=[-extent * direction[0], extent * direction[0]], y=[-extent * direction[1], extent * direction[1]], mode="lines", line=dict(color=GREEN, width=4), name="Selected direction")
        plot.update_xaxes(range=[-extent, extent], constrain="domain")
        plot.update_yaxes(range=[-extent, extent], scaleanchor="x", scaleratio=1)
        chart(plot, 400)
        st.metric("Variance captured along this direction", f"{captured * 100:.1f}%")
        st.caption("Calculated from all tracks in the recommendation sample using these two features; the scatter shows a reproducible subset. This percentage is not the variance explained by the full six-feature PCA.")
        st.latex(r"Cv_k=\lambda_k v_k,\qquad Z_{\mathrm{PCA}}=ZW")
        st.write("The covariance matrix C has orthogonal eigenvectors vₖ: directions of variation. Eigenvalues λₖ quantify the variance along those directions. Sorting them and projecting Z onto the first directions gives a lower-dimensional representation with some information loss.")
        z = scale_catalog(tracks); vals = np.linalg.eigvalsh(np.cov(z, rowvar=False))[::-1]; ratios = vals / vals.sum()
        chart(px.bar(x=[f"PC{i+1}" for i in range(len(vals))], y=ratios*100, labels={"x":"Component", "y":"Variance explained (%)"}, color_discrete_sequence=[GREEN], title="Variance captured by each component"))
        st.caption("This exploratory PCA uses the recommendation sample. It is not an input to the deployed forest.")
    elif module == modules[4]:
        st.header("Linear regression")
        st.latex(r"\hat{y}=X\beta,\qquad \hat{\beta}=\arg\min_{\beta}\sum_i (y_i-x_i^\top\beta)^2")
        st.write("A column of ones in X supplies the intercept; β contains coefficients. Least squares chooses coefficients that minimize squared residuals, the differences between observed and predicted popularity. Geometrically, fitted values are a projection onto the span of X.")
        st.caption("The notebook compares standardized linear and Ridge models. Correlated features can make individual coefficients unstable, and a linear form cannot capture every interaction.")
    elif module == modules[5]:
        st.header("Random forest regression")
        st.write("A tree partitions feature space into regions and predicts from training observations in each leaf. The forest averages 80 trees trained on bootstrap samples; averaging can reduce variance and capture nonlinear interactions.")
        st.caption("The deployed estimator uses max_features=1.0, so all features are considered at each split; randomness also comes from bootstrapping. The notebook's 100-tree model is a different artifact.")
    elif module == modules[6]:
        st.header("Testing predictions")
        st.latex(r"\mathrm{MAE}=\frac{1}{n}\sum_i|y_i-\hat y_i|,\quad \mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2},\quad R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}")
        st.write("Here y is recorded popularity, ŷ is a prediction, and ȳ is the test-set mean. An absolute error of 10 means a prediction misses the recorded score by 10 points. RMSE gives larger errors more weight. Held-out observations test generalization beyond fitting data.")
        st.caption("The deployed artifact's saved metrics include random and artist-list held-out MAE and R², but not RMSE or individual predictions. The notebook additionally reports three-fold cross-validation for its separate models.")
    elif module == modules[7]:
        st.header("Finding similar tracks")
        st.latex(r"\cos(\theta)=\frac{x^\top y}{\|x\|\,\|y\|},\qquad s=\alpha\cos(\theta)+(1-\alpha)\frac{p}{100}")
        st.write("The dot product and vector lengths compare directions of standardized six-feature vectors. The ranking blends this similarity with recorded popularity p; α controls the trade-off. Similar sounds may have very different audiences and popularity scores.")
        st.caption("The blended score is a ranking value, not a probability or percentage.")
    else:
        st.header("What the what-if experiment means")
        st.write("The studio varies one input for one profile while fixing all others: an individual conditional response. A partial dependence plot would instead average responses across many profiles; it is not implemented here.")
        st.write("Global impurity-based forest importance summarizes split use across the model; it does not attribute an individual prediction. Neither feature importance nor a what-if curve establishes causation, and fixed combinations can be rare in real music.")
    st.markdown("[Original notebook](https://github.com/srinjayisaha/spotify-popularity-analysis/blob/main/spotify_analysis.ipynb) · Repository access may be private.")
