"""Spotify Popularity Lab: discovery, prediction and research."""
from __future__ import annotations

import ast
import json
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from spotify_audio_lab.core import PREDICTION_FEATURES, RECOMMENDATION_FEATURES, manual_pca, prepare_tracks, recommend_tracks, standardize_features

st.set_page_config(page_title="Spotify Popularity Lab", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.block-container {max-width: 1200px; padding-top: 2.5rem; padding-bottom: 4rem;}
p, label, button p, [data-testid="stMarkdownContainer"] {font-family: 'Inter', 'Segoe UI', sans-serif;}
h1, h2, h3 {font-family: 'Inter', 'Segoe UI', sans-serif !important; font-weight: 600 !important; letter-spacing: -.015em;}
h1 {font-size: 2.45rem !important; line-height: 1.15 !important;}
h2 {font-size: 1.75rem !important; line-height: 1.25 !important;}
h3 {font-size: 1.35rem !important; line-height: 1.3 !important;}
div[data-testid="stMetricValue"] {font-family: 'Inter', 'Segoe UI', sans-serif; font-size: 2.4rem;}
[data-testid="stSidebar"] {background: #181818;}
[data-testid="stSidebar"] button {justify-content: flex-start; min-height: 2.35rem;}
[data-testid="stSidebar"] button p {text-align: left; width: 100%;}
[class*="st-key-feature_card_"] {background: #1e1f1e; border-radius: 12px;}
</style>""", unsafe_allow_html=True)

GREEN = "#1ED760"
MUTED = "#A1A1AA"
PROFILE = ["danceability", "energy", "valence", "acousticness", "instrumentalness"]

@st.cache_data(show_spinner="Loading the music catalog…")
def load_tracks(name: str) -> pd.DataFrame:
    return prepare_tracks(pd.read_csv(ROOT / "data" / name))

@st.cache_data(show_spinner=False)
def scale_catalog(data: pd.DataFrame) -> np.ndarray:
    return standardize_features(data)

@st.cache_resource(show_spinner="Loading the prediction model…")
def load_model():
    model = joblib.load(ROOT / "models" / "popularity_rf.joblib")
    if tuple(getattr(model, "feature_names_in_", ())) != tuple(PREDICTION_FEATURES):
        raise ValueError("The model's feature names or order do not match the application.")
    return model

def artist_name(value: str) -> str:
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (list, tuple)):
            return ", ".join(map(str, parsed))
    except (ValueError, SyntaxError):
        pass
    return str(value)

@st.cache_data(ttl=86400, max_entries=500, show_spinner=False)
def artwork_url(track_id: str) -> str | None:
    """Use Spotify's public oEmbed metadata; the app works without network access."""
    if not track_id or not track_id.isalnum():
        return None
    url = "https://open.spotify.com/oembed?" + urlencode({"url": f"https://open.spotify.com/track/{track_id}"})
    try:
        with urlopen(Request(url, headers={"User-Agent": "SpotifyPopularityLab/1.0"}), timeout=2) as response:
            image = json.load(response).get("thumbnail_url", "")
        return image if image.startswith("https://") else None
    except (OSError, ValueError, KeyError):
        return None

def show_artwork(row: pd.Series, width: int = 180) -> None:
    image = artwork_url(str(row.get("id", "")))
    if image:
        st.image(image, width=width)
    else:
        st.markdown("♪  **AUDIO / PROFILE**")

def chart(fig, height=320):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, Segoe UI, sans-serif", color="#F4F5F4", size=13), margin=dict(l=15, r=20, t=55, b=20), height=height, legend_title_text="", hoverlabel=dict(bgcolor="#202420"))
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#303630", zeroline=False, automargin=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

try:
    tracks = load_tracks("demo_tracks.csv")
except (OSError, ValueError) as error:
    st.error(f"The demo catalog could not be loaded: {error}")
    st.stop()

if "page" not in st.session_state:
    st.session_state.page = "Discover"
with st.sidebar:
    st.markdown("### Spotify Popularity Lab")
    st.caption("Where music meets data.")
    st.caption("EXPLORE")
    destinations = [
        ("Discover", "Find a song and explore its sound"),
        ("Play", "Guess a song's popularity"),
        ("Prediction Studio", "Create a sound and test the model"),
        ("Research", "Explore the patterns in the data"),
        ("Methodology", "See how the analysis works"),
    ]
    for destination, description in destinations:
        if st.button(destination, key=f"nav_{destination}", type="secondary" if st.session_state.page == destination else "tertiary", width="content", help=description):
            st.session_state.page = destination
            st.rerun()
    st.caption(next(description for destination, description in destinations if destination == st.session_state.page))
page = st.session_state.page

if page == "Discover":
    st.caption("SPOTIFY POPULARITY LAB / SOUND × DATA")
    st.title("Can you predict the next hit?")
    st.write("An experiment in music, statistics and machine learning.")
    action, studio, _ = st.columns([1.2, 1.2, 1.6])
    if action.button("Play Human vs. Machine", type="primary"):
        st.session_state.page = "Play"
        st.rerun()
    if studio.button("Open Prediction Studio"):
        st.session_state.page = "Prediction Studio"
        st.rerun()
    st.subheader("Find a song to start with")
    st.write("Pick a track you know, then see its audio profile and find songs with a similar sound.")
    with st.expander("Need inspiration? Browse popular tracks"):
        featured = tracks.nlargest(3, "popularity")
        for col, (idx, track) in zip(st.columns(3), featured.iterrows()):
            with col:
                show_artwork(track, 200)
                if st.button(track["name"], key=f"featured_{idx}"):
                    st.session_state["track_search"] = track["name"]
                    st.session_state["discovery_pick"] = int(idx)
                    st.rerun()
                st.caption(artist_name(track["artists"]))
    surprise, clear, _ = st.columns([1, 1, 3])
    if surprise.button("Surprise me", help="Pick a track at random from the demo catalog."):
        picked = tracks.sample(n=1).iloc[0]
        st.session_state["track_search"] = picked["name"]
        st.session_state["discovery_pick"] = int(picked.name)
        st.rerun()
    if clear.button("Clear search"):
        st.session_state["track_search"] = ""
        st.session_state.pop("discovery_pick", None)
        st.rerun()
    query = st.text_input("1. Search by track or artist", placeholder="Try a song title or artist name", key="track_search")
    found = tracks.loc[tracks["name"].str.contains(query, case=False, regex=False) | tracks["artists"].str.contains(query, case=False, regex=False)]
    matches = found.nlargest(2000, "popularity")
    if matches.empty:
        st.info("No tracks match that search. Try another title or artist.")
    else:
        st.caption(f"{len(found):,} matching tracks" + (" · showing the 2,000 most popular" if len(found) > len(matches) else "") + ".")
        selected = st.selectbox("2. Choose your starting track", matches.index.tolist(), key="discovery_pick", format_func=lambda i: f"{tracks.loc[i, 'name']} — {artist_name(tracks.loc[i, 'artists'])}")
        seed = tracks.loc[selected]
        st.subheader("Your starting track")
        left, right = st.columns([1, 1.4], gap="large")
        with left:
            show_artwork(seed, 180)
            st.caption("♫  /  TRACK PROFILE")
            st.subheader(seed["name"])
            st.write(artist_name(seed["artists"]))
            st.metric("Spotify popularity", f"{seed['popularity']:.0f} / 100")
            if pd.notna(seed.get("id")):
                st.link_button("Open in Spotify", f"https://open.spotify.com/track/{seed['id']}")
        with right:
            profile = pd.DataFrame({"Feature": [x.capitalize() for x in PROFILE], "Value": [seed[x] for x in PROFILE]})
            chart(px.bar(profile, x="Value", y="Feature", orientation="h", range_x=[0, 1], color_discrete_sequence=[GREEN], title="Audio profile"), 270)
        st.subheader("Tracks with a similar sound")
        st.caption("Audio similarity compares sound profiles; popularity is the score recorded in the source dataset.")
        with st.expander("Advanced settings"):
            alpha = st.slider("Audio similarity weight", 0.0, 1.0, 0.8, 0.05, help="The remaining weight goes to source popularity.")
            popularity_range = st.slider("Popularity range", 0, 100, (0, 100))
            exclude = st.checkbox("Exclude the same artist credit")
            count = st.slider("Number of tracks", 3, 20, 8)
        recs = recommend_tracks(selected, tracks, scale_catalog(tracks), alpha=alpha, n=count, exclude_same_artist=exclude, min_popularity=popularity_range[0], max_popularity=popularity_range[1])
        if recs.empty:
            st.info("No tracks match these settings. Try a wider popularity range.")
        else:
            for _, row in recs.iterrows():
                a, b, c = st.columns([5, 2, 1.3], vertical_alignment="center")
                a.markdown(f"♫　**{row['name']}**  \n　　{artist_name(row['artists'])}")
                b.caption(f"Popularity {row['popularity']:.0f} · Similarity {row['similarity']:.2f}")
                if pd.notna(row.get("id")):
                    c.link_button("Spotify ↗", f"https://open.spotify.com/track/{row['id']}")
            choice = st.selectbox("Compare a recommendation", recs.index.tolist(), format_func=lambda i: f"{tracks.loc[i, 'name']} — {artist_name(tracks.loc[i, 'artists'])}")
            comparison = pd.DataFrame([{"Feature": f.capitalize(), "Value": tracks.loc[i, f], "Track": label} for i, label in [(selected, "Selected track"), (choice, "Recommendation")] for f in PROFILE])
            chart(px.bar(comparison, x="Value", y="Feature", color="Track", orientation="h", barmode="group", range_x=[0, 1], color_discrete_sequence=[GREEN, "#8D9BA6"], title="Compare audio profiles"))

elif page == "Play":
    st.title("Human vs. machine")
    st.write("Five songs. Two guesses. Can you get closer than the model?")
    st.caption("Guess each track's recorded Spotify popularity from 0 to 100. The closer guess wins the round; the lowest total error wins the game.")
    try:
        model = load_model()
    except Exception as error:
        st.error(f"The model could not be loaded: {error}")
        st.stop()
    eligible = tracks.dropna(subset=list(PREDICTION_FEATURES) + ["popularity"])

    def new_game():
        # Mix the recorded score range without disclosing which band comes next.
        bands = pd.cut(eligible["popularity"], bins=[-1, 20, 40, 60, 80, 100], labels=False)
        picks = []
        for band in range(5):
            candidates = eligible.loc[bands == band]
            if not candidates.empty:
                picks.append(int(candidates.sample(n=1).index[0]))
        remaining = eligible.drop(index=picks)
        if len(picks) < 5:
            picks.extend(remaining.sample(n=5-len(picks)).index.tolist())
        return {"indices": np.random.default_rng().permutation(picks).tolist(), "round": 0, "results": []}

    if "game" not in st.session_state:
        st.session_state.game = new_game()
    game = st.session_state.game
    if st.button("Start a new game"):
        st.session_state.game = new_game()
        st.rerun()
    results = game["results"]
    st.progress(min(game["round"] / 5, 1.0), text=f"{game['round']} of 5 rounds complete")
    a, b, c = st.columns(3)
    a.metric("Round", f"{min(game['round'] + 1, 5)} / 5")
    b.metric("Your round wins", sum(r["user_error"] < r["model_error"] for r in results))
    c.metric("Model round wins", sum(r["model_error"] < r["user_error"] for r in results))
    st.caption(f"Total error so far: you {sum(r['user_error'] for r in results):.1f} · model {sum(r['model_error'] for r in results):.1f}. Ties don't count as a round win.")
    st.caption("Tracks are sampled across recorded popularity bands; their order is shuffled.")
    if game["round"] >= 5:
        user_mae = np.mean([r["user_error"] for r in results])
        model_mae = np.mean([r["model_error"] for r in results])
        wins = sum(r["user_error"] < r["model_error"] for r in results)
        st.subheader("That's a wrap")
        st.write("You beat the model on total error." if user_mae < model_mae else "The model wins on total error. Ready for a rematch?" if model_mae < user_mae else "A perfect tie on total error.")
        st.write(f"Your average miss: **{user_mae:.1f} points** · Model: **{model_mae:.1f} points** · Rounds you won: **{wins}**")
        with st.expander("See your five rounds"):
            for position, result in enumerate(results):
                track = tracks.loc[game["indices"][position]]
                st.write(f"**{position + 1}. {track['name']}** · {artist_name(track['artists'])}  ")
                st.caption(f"Recorded {result['actual']:.0f} · You {result['guess']:.0f} (missed by {result['user_error']:.1f}) · Model {result['model']:.1f} (missed by {result['model_error']:.1f})")
    else:
        song = tracks.loc[game["indices"][game["round"]]]
        left, right = st.columns([1, 1.1], gap="large")
        with left:
            st.caption(f"ROUND {game['round'] + 1}  /  MAKE YOUR GUESS")
            show_artwork(song, 180)
            st.subheader(song["name"])
            st.write(artist_name(song["artists"]))
            if pd.notna(song["year"]): st.caption(f"Released {int(song['year'])}")
            if pd.notna(song.get("id")): st.link_button("Listen on Spotify ↗", f"https://open.spotify.com/track/{song['id']}")
            if len(results) == game["round"]:
                with st.form(f"guess_{game['round']}"):
                    guess = st.slider("Your popularity guess", 0, 100, 50, help="This is a recorded Spotify score, not a measure of musical quality.")
                    submitted_guess = st.form_submit_button("Lock in my guess", type="primary")
                if submitted_guess:
                    predicted = float(model.predict(pd.DataFrame([song.loc[list(PREDICTION_FEATURES)].to_dict()], columns=PREDICTION_FEATURES))[0])
                    actual = float(song["popularity"])
                    results.append({"guess": guess, "model": predicted, "actual": actual, "user_error": abs(guess - actual), "model_error": abs(predicted - actual)})
                    st.rerun()
        with right:
            profile = pd.DataFrame({"Feature": [x.capitalize() for x in PROFILE], "Value": [song[x] for x in PROFILE]})
            chart(px.bar(profile, x="Value", y="Feature", orientation="h", range_x=[0, 1], color_discrete_sequence=[GREEN], title="Audio profile"), 270)
        if len(results) > game["round"]:
            result = results[-1]
            st.subheader("You got closer" if result["user_error"] < result["model_error"] else "The model got closer" if result["model_error"] < result["user_error"] else "Dead heat")
            your_score, model_score, recorded_score = st.columns(3)
            your_score.metric("Your prediction", f"{result['guess']:.0f}")
            model_score.metric("Model prediction", f"{result['model']:.1f}")
            recorded_score.metric("Recorded popularity", f"{result['actual']:.0f}")
            comparison = pd.DataFrame({"Estimate": ["Your guess", "Model", "Recorded"], "Popularity": [result["guess"], result["model"], result["actual"]]})
            chart(px.bar(comparison, x="Popularity", y="Estimate", orientation="h", range_x=[0, 100], color="Estimate", color_discrete_sequence=["#A1A9A2", GREEN, "#E7ECE8"], title="The reveal"), 250)
            st.write(f"Your error: **{result['user_error']:.1f}** points · Model error: **{result['model_error']:.1f}** points.")
            if st.button("See final results" if game["round"] == 4 else "Next track", type="primary"):
                game["round"] += 1
                st.rerun()
    st.caption("This is an illustrative game, not an independent model evaluation: we cannot verify whether these tracks were in its training or test set.")

elif page in ("Prediction Studio", "Research", "Methodology"):
    from spotify_audio_lab.presentation import studio, research, methodology
    {"Prediction Studio": studio, "Research": research, "Methodology": methodology}[page](tracks, load_tracks, load_model, scale_catalog, chart, artist_name, ROOT)

elif page == "__legacy_studio__":
    st.title("Prediction Studio")
    st.write("Adjust an audio profile and estimate its popularity score in the source dataset.")
    try:
        model = load_model()
    except (OSError, ValueError, TypeError, ImportError) as error:
        st.error(f"The prediction model could not be loaded: {error}")
        st.stop()
    presets = {"Catalog median": None, "High energy": "energy", "Acoustic": "acousticness", "Dance-oriented": "danceability"}
    preset = st.selectbox("Starting profile", list(presets), help="Preset profiles use actual tracks from the demo catalog.")
    preset_row = None if presets[preset] is None else tracks.dropna(subset=list(PREDICTION_FEATURES)).nlargest(1, presets[preset]).iloc[0]
    if preset_row is not None:
        st.caption(f"Based on {preset_row['name']} — {artist_name(preset_row['artists'])}; inputs outside the control ranges are clipped.")
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        with st.form("prediction_form"):
            st.subheader("Rhythm and intensity")
            values = {}
            descriptions = {"danceability": "How suitable the track is for dancing.", "energy": "Perceived intensity and activity.", "valence": "Musical positiveness, from low to high.", "acousticness": "Confidence that the track is acoustic.", "instrumentalness": "Estimated likelihood of no vocals.", "speechiness": "Presence of spoken words.", "liveness": "Likelihood of a live audience."}
            for feature in ["danceability", "energy", "tempo", "loudness", "valence", "acousticness", "instrumentalness", "speechiness", "liveness", "duration_min"]:
                if feature == "valence": st.subheader("Mood and texture")
                default = float(tracks[feature].median() if preset_row is None else preset_row[feature])
                if feature == "tempo": values[feature] = st.number_input("Tempo (BPM)", 30.0, 250.0, float(np.clip(default, 30, 250)), 1.0, key=f"{preset}_{feature}", help="Speed of the track in beats per minute.")
                elif feature == "loudness": values[feature] = st.number_input("Loudness (dB)", -60.0, 0.0, float(np.clip(default, -60, 0)), 0.5, key=f"{preset}_{feature}", help="Overall loudness in decibels.")
                elif feature == "duration_min": values[feature] = st.number_input("Duration (minutes)", 0.25, 20.0, float(np.clip(default, .25, 20)), 0.1, key=f"{preset}_{feature}")
                else: values[feature] = st.slider(feature.capitalize(), 0.0, 1.0, min(max(default, 0.0), 1.0), 0.01, key=f"{preset}_{feature}", help=descriptions[feature])
            submitted = st.form_submit_button("Predict popularity", type="primary")
        if submitted:
            st.session_state.studio_values = values.copy()
            for key in list(st.session_state):
                if key.startswith("whatif_"):
                    del st.session_state[key]
    with right:
        st.subheader("Your estimate")
        if "studio_values" in st.session_state:
            values = st.session_state.studio_values
            estimate = float(model.predict(pd.DataFrame([values], columns=PREDICTION_FEATURES))[0])
            st.metric("Estimated Spotify popularity", f"{estimate:.0f} / 100")
            st.progress(float(np.clip(estimate / 100, 0, 1)))
            st.caption("An estimate of the dataset's recorded Spotify score, not a probability or guarantee of commercial success.")
            st.caption(f"The score is above {(tracks['popularity'] < estimate).mean() * 100:.0f}% of recorded scores in the popularity-enriched demo catalog. This compares a prediction with observed scores, not a model confidence level.")
            comp = pd.DataFrame([{"Feature": f.capitalize(), "Value": v, "Profile": label} for f in PROFILE for label, v in [("Your profile", values[f]), ("Catalog median", tracks[f].median())]])
            chart(px.bar(comp, x="Value", y="Feature", color="Profile", orientation="h", barmode="group", range_x=[0, 1], color_discrete_sequence=[GREEN, "#8D9BA6"], title="Your profile and catalog median"))
        else:
            st.write("Set the audio characteristics, then select **Predict popularity**.")
            st.caption("Defaults are medians from the 12,000-track demo catalog, which is enriched with popular tracks.")
    if "studio_values" in st.session_state:
        st.subheader("Change the sound")
        st.caption("A conditional model sensitivity analysis, not a causal effect. Some combinations may be uncommon in real music.")
        feature = st.selectbox("Vary one feature", list(PREDICTION_FEATURES), format_func=lambda f: f.replace('_', ' ').capitalize())
        observed = tracks[feature].dropna()
        lo, hi = float(observed.min()), float(observed.max())
        if feature in ("danceability", "energy", "acousticness", "valence", "speechiness", "instrumentalness", "liveness"):
            lo, hi = 0., 1.
        lo, hi = min(lo, float(values[feature])), max(hi, float(values[feature]))
        grid = np.linspace(lo, hi, 51)
        scenario = pd.DataFrame([st.session_state.studio_values] * len(grid), columns=PREDICTION_FEATURES)
        scenario[feature] = grid
        sensitivity = pd.DataFrame({"Feature value": grid, "Predicted popularity": model.predict(scenario)})
        fig = px.line(sensitivity, x="Feature value", y="Predicted popularity", color_discrete_sequence=[GREEN], title=f"Varying {feature.replace('_', ' ')}")
        current = float(st.session_state.studio_values[feature])
        slider_key = f"whatif_{feature}"
        if st.button("Reset to original profile"):
            st.session_state[slider_key] = current
        changed = st.slider(f"Modified {feature.replace('_', ' ')}", min_value=lo, max_value=hi, value=current, key=slider_key, format="%.3f")
        modified = values.copy()
        modified[feature] = changed
        modified_score = float(model.predict(pd.DataFrame([modified], columns=PREDICTION_FEATURES))[0])
        a, b, c = st.columns(3)
        a.metric("Original score", f"{estimate:.1f}")
        b.metric("Modified score", f"{modified_score:.1f}")
        c.metric("Difference", f"{modified_score - estimate:+.1f}")
        st.caption("All other audio characteristics are held constant. Bounds reflect the demo data (0–1 for normalized features).")
        fig.add_scatter(x=[current, changed], y=[estimate, modified_score], mode="markers", marker=dict(size=11, color=["#F2F4F2", GREEN]), text=["Original", "Modified"], name="Selected profiles")
        fig.update_yaxes(range=[0, 100])
        chart(fig)

elif page == "__legacy_research__":
    st.title("Research")
    st.write("How do audio characteristics relate to popularity in the source catalog?")
    try:
        data = load_tracks("analysis_tracks.csv")
    except (OSError, ValueError) as error:
        st.error(f"The analysis sample could not be loaded: {error}")
        st.stop()
    st.caption(f"A random sample of {len(data):,} cleaned tracks. Popularity is a historical snapshot; the source catalog is not representative of all music.")
    st.subheader("Has popular music become more danceable?")
    threshold = st.slider("Minimum popularity", 0, 100, 70)
    filtered = data.loc[(data.popularity >= threshold) & data.year.notna()]
    annual = filtered.groupby("year", as_index=False).agg(danceability=("danceability", "mean"), tracks=("danceability", "size"))
    if annual.empty:
        st.info("No tracks match this threshold.")
    else:
        chart(px.line(annual, x="year", y="danceability", hover_data=["tracks"], labels={"year": "Release year", "danceability": "Mean danceability", "tracks": "Tracks"}, color_discrete_sequence=[GREEN], title="Mean danceability by release year"))
        st.caption(f"{len(filtered):,} sampled tracks meet the threshold. Hover for annual counts; years with few tracks are unstable and cannot establish a general trend.")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Which characteristics move together?")
        corr = data[list(RECOMMENDATION_FEATURES)].corr()
        chart(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu", title="Audio feature correlations"), 380)
        st.caption("Pearson correlations describe linear associations in this sample, not causal relationships.")
    with b:
        st.subheader("How do scores vary?")
        hist = data.groupby(pd.cut(data.popularity, bins=[-1, 20, 40, 60, 80, 100], include_lowest=True), observed=True).size().reset_index(name="Tracks")
        hist["Popularity range"] = ["0–20", "21–40", "41–60", "61–80", "81–100"]
        chart(px.bar(hist, x="Popularity range", y="Tracks", color_discrete_sequence=[GREEN], title="Popularity distribution"), 380)
        st.caption("Counts reflect this random sample of the cleaned source, not a current Spotify-wide distribution.")
    with st.expander("Compare audio characteristics across popularity groups"):
        grouped = data.copy()
        grouped["Popularity group"] = pd.cut(grouped.popularity, bins=[-1, 20, 40, 60, 80, 100], labels=["0–20", "21–40", "41–60", "61–80", "81–100"])
        feature = st.selectbox("Audio characteristic", PROFILE, format_func=str.capitalize)
        means = grouped.groupby("Popularity group", observed=True).agg(mean=(feature, "mean"), tracks=(feature, "count")).reset_index()
        chart(px.bar(means, x="Popularity group", y="mean", hover_data=["tracks"], labels={"mean": f"Mean {feature}", "tracks": "Tracks"}, color_discrete_sequence=[GREEN], title="Mean audio feature by popularity group"))
        st.caption("Group sizes differ; associations are observational and do not imply causation.")

else:
    st.title("Methodology")
    st.write("From audio measurements to an evaluated prediction model.")
    st.caption("RAW DATA  →  CLEANING  →  STANDARDIZATION  →  COVARIANCE & PCA  →  MODELING  →  EVALUATION")
    st.subheader("Preparing the data")
    st.write("Duplicate title and artist pairs are removed, required audio values are checked, and duration is converted from milliseconds to minutes. Recommendations use six standardized features; the forest uses ten raw numeric features.")
    st.latex(r"z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}")
    st.caption("Standardization puts tempo and loudness on comparable scales with 0–1 audio features for similarity and PCA. Tree-based prediction does not require it.")
    scaled = scale_catalog(tracks)
    covariance, eigenvalues, explained, projection = manual_pca(scaled)
    st.subheader("Covariance and principal components")
    st.write("Covariance summarizes how standardized features vary together. PCA uses its eigenvectors as new directions and their eigenvalues to measure variance along those directions.")
    st.latex(r"C=\frac{Z^\top Z}{n-1},\qquad Cv_k=\lambda_k v_k")
    variance = pd.DataFrame({"Component": [f"PC{i+1}" for i in range(len(explained))], "Variance explained (%)": explained * 100})
    chart(px.bar(variance, x="Component", y="Variance explained (%)", color_discrete_sequence=[GREEN], title="PCA variance in the recommendation sample"), 260)
    st.caption("The first two components provide a lower-dimensional view; they do not preserve all information. The sample is enriched with popular tracks.")
    with st.expander("Least squares and Random Forest"):
        st.latex(r"\hat{\beta}=\arg\min_{\beta}\sum_i(y_i-x_i^\top\beta)^2")
        st.write("Least squares fits a linear relationship by minimizing squared residuals. The Random Forest averages many decision trees and can represent nonlinear relationships and interactions. Neither establishes causation.")
    st.subheader("Held-out model evaluation")
    try:
        metrics = json.loads((ROOT / "models" / "model_metrics.json").read_text())
        a, b, c = st.columns(3)
        a.metric("Forest MAE", f"{metrics['mae']:.2f}")
        b.metric("Forest R²", f"{metrics['r2']:.3f}")
        c.metric("Mean baseline MAE", f"{metrics['baseline_mae']:.2f}")
        st.caption(f"Random held-out test: {metrics['test_rows']:,} tracks; model training: {metrics['training_rows']:,} tracks. MAE is average absolute error in popularity points. R² compares residual variance with a mean reference.")
        st.write(f"A separately trained artist-list split produced MAE {metrics['group_mae']:.2f} and R² {metrics['group_r2']:.3f}, versus baseline MAE {metrics['group_baseline_mae']:.2f}.")
    except (OSError, ValueError, KeyError):
        st.warning("Saved evaluation metrics are unavailable.")
    st.caption("Artist lists are grouped as complete credits, so collaborators can cross the split. Neither split establishes performance for future releases. Artist recognition, promotion, timing and audience behavior are not modeled.")
    with st.expander("How the forest uses its inputs"):
        try:
            model = load_model()
            importance = pd.DataFrame({"Feature": PREDICTION_FEATURES, "Importance": model.feature_importances_}).sort_values("Importance")
            chart(px.bar(importance, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[GREEN], title="Forest impurity-based importance"), 360)
            st.caption("This is a global summary of split importance, not a contribution to any individual prediction. Correlated features can share importance.")
        except (OSError, ValueError, TypeError, ImportError) as error:
            st.warning(f"Model importance is unavailable: {error}")
