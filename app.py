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
from spotify_audio_lab.core import PREDICTION_FEATURES, prepare_tracks, recommend_tracks, standardize_features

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
