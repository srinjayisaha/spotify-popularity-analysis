from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders_without_exception() -> None:
    """Smoke-test the public entry point with its generated deployment assets."""
    app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=30).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Spotify Audio Lab"
    app.text_input[0].set_value("no-such-track-xyz-123").run(timeout=30)
    assert not app.exception
    assert any("No tracks match" in message.value for message in app.info)
    app.text_input[0].set_value("").run(timeout=30)
    assert not app.exception
    assert len(app.dataframe) > 0
