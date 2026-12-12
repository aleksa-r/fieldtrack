from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_runs_on_example_fleet():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Machines", "Fields worked", "Field area"} <= labels
    assert any("Ground-truth labels found" in s.value for s in at.success)
