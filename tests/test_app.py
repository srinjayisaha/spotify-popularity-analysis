from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders_without_exception() -> None:
    """Smoke-test the public entry point with its generated deployment assets."""
    app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=30).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Can you predict the next hit?"
    app.text_input[0].set_value("no-such-track-xyz-123").run(timeout=30)
    assert not app.exception
    assert any("No tracks match" in message.value for message in app.info)
    app.text_input[0].set_value("").run(timeout=30)
    assert not app.exception
    next(button for button in app.button if button.label == "Surprise me").click().run(timeout=30)
    assert not app.exception
    assert app.text_input[0].value
    assert app.selectbox[0].value == app.session_state.discovery_pick
    next(button for button in app.button if button.label == "Clear search").click().run(timeout=30)
    assert not app.exception
    assert app.text_input[0].value == ""


def test_prediction_form_runs() -> None:
    app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=30).run()
    next(button for button in app.button if button.label == "Prediction Studio").click().run(timeout=30)
    next(button for button in app.button if button.label == "Generate prediction").click().run(timeout=30)
    assert not app.exception
    assert any(metric.label == "Estimated Spotify popularity" for metric in app.metric)
    original = next(metric.value for metric in app.metric if metric.label == "Profile A · original")
    assert next(metric.value for metric in app.metric if metric.label == "Profile B · modified") == original
    next(slider for slider in app.slider if slider.label == "Modified danceability").set_value(0.95).run(timeout=30)
    assert not app.exception
    modified = next(metric.value for metric in app.metric if metric.label == "Profile B · modified")
    values = dict(app.session_state.studio_values)
    values["danceability"] = 0.95
    import joblib
    import pandas as pd
    model = joblib.load(Path(__file__).parents[1] / "models" / "popularity_rf.joblib")
    expected = model.predict(pd.DataFrame([values], columns=model.feature_names_in_))[0]
    assert modified == f"{expected:.1f}"
    next(button for button in app.button if button.label == "Reset to original profile").click().run(timeout=30)
    assert next(metric.value for metric in app.metric if metric.label == "Profile B · modified") == original
    baseline = dict(app.session_state.studio_values)
    next(box for box in app.selectbox if box.label == "Choose one characteristic").set_value("tempo").run(timeout=30)
    slider = next(slider for slider in app.slider if slider.label == "Modified tempo")
    slider.set_value(180.0).run(timeout=30)
    values = baseline.copy()
    values["tempo"] = 180.0
    expected = model.predict(pd.DataFrame([values], columns=model.feature_names_in_))[0]
    assert next(metric.value for metric in app.metric if metric.label == "Profile B · modified") == f"{expected:.1f}"
    assert dict(app.session_state.studio_values) == baseline


def test_research_and_methodology_render() -> None:
    app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=30).run()
    for page in ("Research", "Methodology"):
        next(button for button in app.button if button.label == page).click().run(timeout=30)
        assert not app.exception
        assert len(app.header) >= 6
        if page == "Research":
            assert next(metric.value for metric in app.metric if metric.label == "Median popularity score") == "27 / 100"
            assert next(metric.value for metric in app.metric if metric.label == "Tracks with a score of zero") == "7.7%"
            next(slider for slider in app.slider if slider.label == "Minimum recorded popularity").set_value(100).run(timeout=30)
            assert not app.exception
            assert any("aren't two complete decades" in item.value for item in app.markdown)
        else:
            next(slider for slider in app.slider if slider.label == "Angle between two illustrative vectors").set_value(90).run(timeout=30)
            assert next(metric.value for metric in app.metric if metric.label == "Cosine similarity") == "0.000"


def test_game_reveals_once_and_advances() -> None:
    app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=30).run()
    next(button for button in app.button if button.label == "Play").click().run(timeout=30)
    for round_number in range(5):
        next(button for button in app.button if button.label == "Lock in my guess").click().run(timeout=30)
        assert not app.exception
        assert len(app.session_state.game["results"]) == round_number + 1
        assert not any(button.label == "Lock in my guess" for button in app.button)
        next(button for button in app.button if button.label == ("See final results" if round_number == 4 else "Next track")).click().run(timeout=30)
    assert app.session_state.game["round"] == 5
