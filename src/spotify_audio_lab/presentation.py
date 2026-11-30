"""Guided studio and research views, backed by the project's existing assets."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

from spotify_audio_lab.core import PREDICTION_FEATURES, RECOMMENDATION_FEATURES

GREEN = "#1ED760"
BLUE = "#8AB4F8"
AMBER = "#E7B66B"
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
ENDPOINTS = {
    "danceability": ("Less danceable", "More danceable"), "energy": ("Calm", "Intense"),
    "valence": ("Less positive", "More positive"), "acousticness": ("Less acoustic", "More acoustic"),
    "instrumentalness": ("More likely vocals", "More likely instrumental"), "speechiness": ("Less speech", "More speech"),
    "liveness": ("Less likely live", "More likely live"), "tempo": ("Slower", "Faster"),
    "loudness": ("Quieter", "Louder"), "duration_min": ("Shorter", "Longer"),
}


def feature_visual(feature: str, fraction: float) -> str:
    """Return a decorative meter, never an audio waveform or model explanation."""
    fraction = float(np.clip(fraction, 0, 1))
    if feature == "valence":
        selected = int(round(fraction * 20))
        shapes = "".join(
            f'<circle cx="{12 + i * 19}" cy="30" r="{7 if i == selected else 4}" fill="{"#1ED760" if i <= selected else "#444944"}" />'
            for i in range(21)
        )
    else:
        bars = []
        for i in range(60):
            envelope = .25 + .75 * abs(np.sin(i * .37 + .4) * np.cos(i * .13 + 1.1))
            height = 7 + (14 + 36 * fraction) * envelope
            color = "#1ED760" if i / 59 <= fraction else "#315f3e"
            bars.append(f'<rect x="{i * 6.7:.1f}" y="{30-height/2:.1f}" width="4" height="{height:.1f}" rx="2" fill="{color}" />')
        shapes = "".join(bars)
    return f'<svg viewBox="0 0 400 60" width="100%" height="60" role="img" aria-label="Illustrative visual meter, not a measured audio signal">{shapes}</svg>'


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
    st.subheader("01 / Find your sound")
    st.write("Explore the characteristics that define a track's audio profile.")
    st.caption("Visual meters are illustrative, not measured waveforms or model outputs.")
    with st.container():
        values = {}
        def control(feature):
            raw = float(reference[feature].median() if source is None else source[feature])
            lo, hi = BOUNDS.get(feature, (0., 1.))
            default = float(np.clip(raw, lo, hi))
            label = {"tempo": "Tempo (BPM)", "loudness": "Loudness (dB)", "duration_min": "Duration (minutes)"}.get(feature, feature.capitalize())
            key = f"{preset}_{feature}"
            current = float(st.session_state.get(key, default))
            with st.container(border=True, key=f"feature_card_{feature}"):
                title, number = st.columns([4, 1], vertical_alignment="center")
                title.markdown(f"**{label}**")
                number.markdown(f":green[{current:.2f}]")
                st.caption(HELP[feature])
                st.image(feature_visual(feature, (current - lo) / (hi - lo)), width="stretch")
                values[feature] = st.slider(label, lo, hi, default, .01 if feature not in BOUNDS else (.1 if feature == "duration_min" else .5), key=key, label_visibility="collapsed")
                low, high = ENDPOINTS[feature]
                a, b = st.columns(2)
                a.caption(low)
                b.markdown(f'<p style="text-align:right; color:#A7ADA8; font-size:0.8rem;">{high}</p>', unsafe_allow_html=True)
                st.caption(f"Range: {lo:g}–{hi:g}" + (" BPM" if feature == "tempo" else " dB" if feature == "loudness" else " min" if feature == "duration_min" else ""))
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
        submitted = st.button("Generate prediction", type="primary")
    with st.expander("Hear examples from the catalog"):
        example_feature = st.selectbox("Compare examples by", PROFILE, format_func=str.capitalize)
        valid_examples = eligible[(eligible[example_feature] >= 0) & (eligible[example_feature] <= 1)].sort_values(example_feature)
        for label, row in [("Lower", valid_examples.iloc[0]), ("Higher", valid_examples.iloc[-1])]:
            st.write(f"{label}: **{row['name']}** — {artist_name(row['artists'])} · {example_feature} {row[example_feature]:.2f}")
            if pd.notna(row.get("id")):
                st.link_button(f"Listen to {label.lower()} example", f"https://open.spotify.com/track/{row['id']}")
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
    distribution = px.histogram(reference, x="popularity", nbins=20, color_discrete_sequence=[BLUE], labels={"popularity": "Recorded popularity (0–100)", "count": "Tracks"}, title="Your estimate among recorded scores")
    distribution.add_vline(x=original, line_color=AMBER, line_width=3, annotation_text=f"Estimate {original:.1f}")
    distribution.update_xaxes(range=[0, 100], dtick=20)
    chart(distribution, 260)
    comp = pd.DataFrame([{"Feature": f.capitalize(), "Value": val, "Profile": label} for f in PROFILE for label, val in [("Your profile", baseline[f]), ("Sample median", reference[f].median())]])
    chart(px.scatter(comp, x="Value", y="Feature", color="Profile", range_x=[0, 1], color_discrete_sequence=[GREEN, BLUE], title="Your profile and the sample median", labels={"Value": "Normalized audio feature (0–1)", "Feature": ""}), 290)
    with st.expander("How reliable is this estimate?"):
        st.write("The deployed model's held-out mean absolute error is 11.85 points, compared with 15.25 for the training-mean baseline. This is an average, not an error bound for an individual song. No prediction interval is available.")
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
    fig.add_scatter(x=[current, modified_value], y=[original, changed], mode="markers", marker=dict(size=12, color=[BLUE, AMBER]), text=["Original profile", "Modified profile"], hovertemplate="%{text}<br>Feature: %{x:.2f}<br>Prediction: %{y:.1f}<extra></extra>", name="Profiles A and B")
    fig.update_yaxes(range=[0, 100], dtick=20); chart(fig)
    st.caption("The line connects 101 evaluated values as steps; the forest may also change between sampled values. Markers are exact model predictions.")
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
    st.markdown("**In this story** · [The dataset](#01-understanding-the-dataset) · [Music over time](#02-how-has-music-changed-over-time) · [Relationships](#03-which-characteristics-move-together) · [PCA](#04-can-we-reduce-the-complexity-of-sound) · [Prediction](#05-what-predicts-popularity) · [Limitations](#06-what-can-the-model-not-explain)")
    if True:
        st.header("01 / Understanding the dataset")
        st.subheader("Popularity is unevenly distributed")
        st.write("Half of the tracks in this research sample have a recorded popularity score at or below the median.")
        zero_count = int(data.popularity.eq(0).sum())
        total = len(data)
        median = float(data.popularity.median())
        first, second = st.columns(2)
        first.metric("Median popularity score", f"{median:g} / 100")
        second.metric("Tracks with a score of zero", f"{zero_count / total:.1%}")
        left, right = st.columns([1, 1], vertical_alignment="center")
        with left:
            ring = go.Figure(go.Pie(labels=["Zero score", "Above zero"], values=[zero_count, total - zero_count], hole=.75, sort=False, marker=dict(colors=[GREEN, "#303630"]), textinfo="none", hovertemplate="%{label}: %{value:,} tracks (%{percent})<extra></extra>"))
            ring.add_annotation(text=f"<b>{zero_count:,}</b><br>zero-score tracks", x=.5, y=.5, xref="paper", yref="paper", showarrow=False, font=dict(size=21, color="#F4F5F4"))
            ring.update_layout(showlegend=False, margin=dict(l=5, r=5, t=5, b=5))
            chart(ring, 280)
        with right:
            st.subheader("Understanding the sample")
            st.write(f"{zero_count:,} of {total:,} sampled tracks have a recorded score of zero. That concentration is worth investigating when evaluating prediction errors.")
            st.caption("The score reflects the dataset snapshot. A zero does not tell us why the score was recorded as zero.")
        st.caption("Recorded popularity scale · 0 to 100")
        st.progress(float(np.clip(median / 100, 0, 1)), text=f"Sample median: {median:g}")
        st.write("The notebook studies danceability, energy, acousticness, valence and duration. The modeling workflow adds tempo, loudness, speechiness, instrumentalness and liveness.")
        counts = data.groupby("popularity").size().reset_index(name="Tracks")
        fig = px.bar(counts, x="popularity", y="Tracks", color_discrete_sequence=[BLUE], labels={"popularity": "Recorded popularity (0–100)"}, title="Recorded popularity in the analysis sample")
        fig.update_xaxes(range=[0, 100], dtick=20)
        fig.add_vline(x=float(data.popularity.median()), line_dash="dash", line_color=AMBER, annotation_text=f"Median {data.popularity.median():.0f}", annotation_position="top right")
        fig.add_annotation(x=0, y=int((data.popularity == 0).sum()), text=f"{(data.popularity == 0).sum():,} zero scores", showarrow=True, ax=80, ay=-25)
        chart(fig)
        st.write(f"The sample median is **{data.popularity.median():.0f}**; {int((data.popularity == 0).sum()):,} of {len(data):,} tracks have a recorded score of zero.")
        st.caption("Preparation removes duplicate title–artist pairs and records missing key audio values; date parsing can leave years missing. A historical catalog is not a representative sample of all music or current listening.")
    if True:
        st.header("02 / How has music changed over time?")
        st.write("Compare the average sound of all sampled tracks with the subset that meets a popularity threshold.")
        feature = st.segmented_control("Explore an audio characteristic", ["danceability", "energy", "acousticness", "valence"], default="danceability", required=True, format_func=str.capitalize)
        with st.expander("Adjust the popularity threshold"):
            threshold = st.slider("Minimum recorded popularity", 0, 100, 70)
        dated = data[data.year.notna()].copy(); dated["Decade"] = (dated.year // 10 * 10).astype(int)
        groups = []
        for label, subset in [("All tracks", dated), (f"Popularity ≥ {threshold}", dated[dated.popularity >= threshold])]:
            frame = subset.groupby("Decade").agg(Mean=(feature, "mean"), Tracks=(feature, "count"))
            if not frame.empty:
                frame = frame.reindex(range(int(dated.Decade.min()), int(dated.Decade.max()) + 10, 10)).rename_axis("Decade").reset_index()
            frame["Group"] = label; groups.append(frame)
        trend = pd.concat(groups)
        popular_label = f"Popularity ≥ {threshold}"
        trend.loc[(trend.Group == popular_label) & (trend.Tracks < 30), "Mean"] = np.nan
        fig = px.line(trend, x="Decade", y="Mean", color="Group", markers=True, hover_data={"Tracks": ":,.0f", "Mean": ":.3f"}, color_discrete_sequence=[BLUE, AMBER], labels={"Mean": f"Average {feature} (0–1)", "Decade": "Release decade", "Group": "Sample"}, title=f"How {feature} varies by decade")
        fig.update_yaxes(range=[0, 1], dtick=.25)
        fig.update_xaxes(dtick=20)
        chart(fig, 340)
        popular = trend[(trend.Group == popular_label) & trend.Mean.notna() & (trend.Decade + 9 <= dated.year.max())].sort_values("Decade")
        with st.container(border=True):
            st.caption("KEY TAKEAWAY  /  THE SELECTED SAMPLE")
            if len(popular) >= 2:
                previous, latest = popular.iloc[-2], popular.iloc[-1]
                diff = float(latest.Mean - previous.Mean)
                direction = "higher" if diff > 0.005 else "lower" if diff < -0.005 else "almost unchanged"
                st.write(f"Among tracks scoring **{threshold} or above**, average {feature} was **{latest.Mean:.2f}** in the {int(latest.Decade)}s, {direction} than **{previous.Mean:.2f}** in the {int(previous.Decade)}s. Those groups contain **{int(latest.Tracks):,}** and **{int(previous.Tracks):,}** sampled tracks, respectively.")
                st.caption("This compares the two most recent complete decades with at least 30 tracks in the selected subset; it is descriptive, not a causal trend.")
            elif len(popular) == 1:
                latest = popular.iloc[-1]
                all_same_decade = trend[(trend.Group == "All tracks") & (trend.Decade == latest.Decade)].iloc[0]
                diff = float(latest.Mean - all_same_decade.Mean)
                direction = "higher" if diff > 0.005 else "lower" if diff < -0.005 else "close to"
                st.write(f"In the {int(latest.Decade)}s, the **{int(latest.Tracks):,}** tracks scoring {threshold} or above averaged **{latest.Mean:.2f}** for {feature}, {direction} the **{all_same_decade.Mean:.2f}** average across all **{int(all_same_decade.Tracks):,}** sampled tracks from that decade.")
                st.caption("This is the only complete decade with at least 30 matching tracks; the two groups overlap.")
            else:
                st.write("There aren't two complete decades with at least 30 matching tracks to make a useful recent-decade comparison. Try lowering the threshold.")
            st.caption("The popular subset is included in the all-tracks line. Catalog coverage and popularity change over time, so this sample does not represent the full history of music.")
        with st.expander("See how many tracks support each decade"):
            count_data = trend.loc[trend.Group == popular_label, ["Decade", "Tracks"]].fillna({"Tracks": 0})
            bars = px.bar(count_data, x="Decade", y="Tracks", color_discrete_sequence=[AMBER], labels={"Decade": "Release decade", "Tracks": "Sampled tracks"}, title=f"Tracks with recorded popularity ≥ {threshold}")
            bars.add_hline(y=30, line_dash="dash", line_color="#A7ADA8", annotation_text="30-track display threshold")
            chart(bars, 260)
            st.caption("Decades below 30 tracks are omitted from the popular-track line; missing decades are not connected. The latest decade may be incomplete.")
    if True:
        st.header("03 / Which characteristics move together?")
        corr = data[list(RECOMMENDATION_FEATURES)].corr()
        chart(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu", title="Pearson correlations in the analysis sample"), 430)
        st.write(f"Energy and acousticness have a correlation of **{corr.loc['energy', 'acousticness']:.2f}** in this sample. A negative value means they tend to move in opposite directions; it does not establish causation.")
        st.caption("Correlated inputs complicate interpretation of regression coefficients and motivate examining lower-dimensional structure.")
    if True:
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
    if True:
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
    if True:
        st.header("06 / What can the model not explain?")
        st.write("Artist recognition, promotion, playlist placement, release timing and audience behavior may matter but are not modeled. Popularity changes over time, and the catalog is not a random sample of all music.")
        st.write("A useful next question: how well does the model predict later releases or tracks by entirely unseen artists? The existing artist-list split does not prevent individual collaborators crossing the split.")
    st.markdown("[Read the original notebook](https://github.com/srinjayisaha/spotify-popularity-analysis/blob/main/spotify_analysis.ipynb) · Repository access may be private.")


def methodology(tracks, load_tracks, load_model, scale_catalog, chart, artist_name, root):
    st.title("Methodology")
    st.write("How the measurements become a model — and what the mathematics tells us.")
    st.caption("DATA → STANDARDIZATION → COVARIANCE → PCA → REGRESSION → EVALUATION")
    st.markdown("**Learning pathway** · [Prepare the data](#from-records-to-feature-vectors) · [Geometry of sound](#putting-features-on-comparable-scales) · [Predictive models](#linear-regression) · [Evaluation](#testing-predictions)")
    features = list(RECOMMENDATION_FEATURES)
    if True:
        st.header("From records to feature vectors")
        st.write("The preparation script removes duplicate title–artist pairs and rows missing key audio values, parses dates and converts duration from milliseconds to minutes. The prediction target is the existing popularity score; it is excluded from the ten predictors.")
        st.dataframe(tracks.loc[:2, ["name", "duration_ms", "duration_min", "danceability", "energy", "popularity"]], hide_index=True)
        st.caption("The 75,000-track modeling sample is split 80/20. The model uses raw numeric values; model inputs missing any prediction feature are dropped. This prevents direct target inclusion, but related recordings can cross the random split.")
    if True:
        st.header("Putting features on comparable scales")
        st.latex(r"z_{ij} = \frac{x_{ij}-\mu_j}{\sigma_j}")
        st.write("For feature j, subtract the catalog mean μ and divide by its standard deviation σ. Without this, tempo in BPM can dominate danceability on a 0–1 scale. Standardization supports cosine similarity and PCA; the forest uses unscaled values.")
        sample = tracks.loc[:2, features]; z = StandardScaler().fit_transform(tracks[features])
        feature = st.selectbox("Inspect a feature", features, format_func=str.capitalize)
        index = features.index(feature)
        values = pd.DataFrame({"Raw measurement": tracks[feature].to_numpy(), "Standard deviations from mean": z[:, index]})
        st.caption(f"{feature.capitalize()} in the recommendation sample: mean {tracks[feature].mean():.2f}, population standard deviation {tracks[feature].std(ddof=0):.2f}.")
        a, b = st.columns(2)
        with a:
            chart(px.histogram(values, x="Raw measurement", nbins=30, color_discrete_sequence=[BLUE], title="Before standardization", labels={"count": "Tracks"}), 260)
        with b:
            chart(px.histogram(values, x="Standard deviations from mean", nbins=30, color_discrete_sequence=[AMBER], title="After standardization", labels={"count": "Tracks"}), 260)
        st.dataframe(pd.concat({"Raw": sample.reset_index(drop=True), "Standardized": pd.DataFrame(z[:3], columns=features)}, axis=1))
        st.caption("The recommendation sample supplies its own means and scales; this example is not the prediction model's training preprocessing.")
    if True:
        st.header("Covariance as a matrix")
        z = scale_catalog(tracks); cov = np.cov(z, rowvar=False)
        st.latex(r"Z\in\mathbb{R}^{n\times p},\qquad C=\frac{Z^\top Z}{n-1}")
        st.write(f"Here Z has {len(tracks):,} rows (tracks) and {len(features)} columns (features). C is symmetric because covariance is unchanged when the two features are swapped. Its diagonal holds variances; off-diagonal entries describe joint variation.")
        st.dataframe(pd.DataFrame(cov, index=features, columns=features))
        st.caption("Computed from the deployed recommendation sample; the notebook also performs this calculation on its own recommendation data.")
    if True:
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
        _, pair_vectors = np.linalg.eigh(pair_cov)
        principal = pair_vectors[:, -1]
        plot.add_scatter(x=[-extent * principal[0], extent * principal[0]], y=[-extent * principal[1], extent * principal[1]], mode="lines", line=dict(color=AMBER, width=2, dash="dash"), name="First principal component")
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
    if True:
        st.header("Linear regression")
        st.write("Move the line to see how its errors change. Each point is a real track from the demo sample; this two-variable example illustrates the idea behind the notebook's multivariable regression.")
        sample = tracks.sample(n=min(100, len(tracks)), random_state=42)
        x = sample["danceability"].to_numpy(); y = sample["popularity"].to_numpy()
        slope = st.slider("Line slope", -100, 100, 20)
        intercept = st.slider("Line intercept", 0, 100, 30)
        fitted_slope, fitted_intercept = np.polyfit(x, y, 1)
        fig = px.scatter(x=x, y=y, labels={"x": "Danceability (0–1)", "y": "Recorded popularity (0–100)"}, opacity=.5, color_discrete_sequence=[BLUE], title="A line through observed tracks")
        for xi, yi in zip(x[:25], y[:25]):
            fig.add_scatter(x=[xi, xi], y=[yi, intercept + slope * xi], mode="lines", line=dict(color=AMBER, width=1), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=[0, 1], y=[intercept, intercept + slope], mode="lines", line=dict(color=GREEN), name="Your line")
        fig.add_scatter(x=[0, 1], y=[fitted_intercept, fitted_intercept + fitted_slope], mode="lines", line=dict(color=AMBER, dash="dash"), name="Least squares")
        fig.update_yaxes(range=[0, 100]); chart(fig, 380)
        st.caption(f"Your line's sum of squared errors across 100 sampled tracks: {np.sum((y - (intercept + slope*x))**2):,.0f}. Vertical residuals are shown for the first 25 points; the fitted line minimizes squared errors across all points.")
        st.latex(r"\hat{y}=X\beta,\qquad \hat{\beta}=\arg\min_{\beta}\sum_i (y_i-x_i^\top\beta)^2")
        st.write("A column of ones in X supplies the intercept; β contains coefficients. Least squares chooses coefficients that minimize squared residuals, the differences between observed and predicted popularity. Geometrically, fitted values are a projection onto the span of X.")
        st.caption("The notebook compares standardized linear and Ridge models. Correlated features can make individual coefficients unstable, and a linear form cannot capture every interaction.")
    if True:
        st.header("Random forest regression")
        st.write("A tree partitions feature space into regions and predicts from training observations in each leaf. The forest averages 80 trees trained on bootstrap samples; averaging can reduce variance and capture nonlinear interactions.")
        st.caption("The deployed estimator uses max_features=1.0, so all features are considered at each split; randomness also comes from bootstrapping. The notebook's 100-tree model is a different artifact.")
    if True:
        st.header("Testing predictions")
        st.latex(r"\mathrm{MAE}=\frac{1}{n}\sum_i|y_i-\hat y_i|,\quad \mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2},\quad R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}")
        st.write("Here y is recorded popularity, ŷ is a prediction, and ȳ is the test-set mean. An absolute error of 10 means a prediction misses the recorded score by 10 points. RMSE gives larger errors more weight. Held-out observations test generalization beyond fitting data.")
        st.caption("The deployed artifact's saved metrics include random and artist-list held-out MAE and R², but not RMSE or individual predictions. The notebook additionally reports three-fold cross-validation for its separate models.")
    if True:
        st.header("When do two songs sound alike?")
        st.write("Cosine similarity measures how closely two feature vectors point in the same direction. Move the angle to see how their alignment changes.")
        angle = st.slider("Angle between two illustrative vectors", 0, 180, 45)
        radians = np.deg2rad(angle)
        fig = px.scatter(x=[0], y=[0], labels={"x": "First dimension", "y": "Second dimension"}, title="Two unit vectors")
        fig.add_scatter(x=[0, 1], y=[0, 0], mode="lines+markers+text", text=["", "A"], textposition="top center", line=dict(color=GREEN, width=4), name="Vector A")
        fig.add_scatter(x=[0, np.cos(radians)], y=[0, np.sin(radians)], mode="lines+markers+text", text=["", "B"], textposition="top center", line=dict(color=BLUE, width=4), name="Vector B")
        arc = np.linspace(0, radians, 40)
        fig.add_scatter(x=.25*np.cos(arc), y=.25*np.sin(arc), mode="lines", line=dict(color=AMBER, width=3), name="Angle")
        fig.update_xaxes(range=[-1.2, 1.2]); fig.update_yaxes(range=[-1.2, 1.2], scaleanchor="x", scaleratio=1)
        chart(fig, 330)
        similarity = float(np.cos(radians))
        a, b = st.columns(2)
        a.metric("Cosine similarity", f"{similarity:.3f}")
        b.metric("Direction", "Same" if angle == 0 else "Opposite" if angle == 180 else "Perpendicular" if angle == 90 else "Acute angle" if angle < 90 else "Obtuse angle")
        st.caption("Illustrative two-dimensional unit vectors. In the recommendation engine, each track is a six-dimensional standardized audio-feature vector, not a physical direction.")
        st.latex(r"\cos(\theta)=\frac{x^\top y}{\|x\|\,\|y\|},\qquad s=\alpha\cos(\theta)+(1-\alpha)\frac{p}{100}")
        st.write("The dot product and vector lengths compare directions of standardized six-feature vectors. The ranking blends this similarity with recorded popularity p; α controls the trade-off. Similar sounds may have very different audiences and popularity scores.")
        st.caption("The blended score is a ranking value, not a probability or percentage.")
    if True:
        st.header("What the what-if experiment means")
        st.write("The studio varies one input for one profile while fixing all others: an individual conditional response. A partial dependence plot would instead average responses across many profiles; it is not implemented here.")
        st.write("Global impurity-based forest importance summarizes split use across the model; it does not attribute an individual prediction. Neither feature importance nor a what-if curve establishes causation, and fixed combinations can be rare in real music.")
    st.markdown("[Original notebook](https://github.com/srinjayisaha/spotify-popularity-analysis/blob/main/spotify_analysis.ipynb) · Repository access may be private.")
