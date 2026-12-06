"""Smoke tests: every page of the Streamlit app runs without exceptions."""
import pytest
from streamlit.testing.v1 import AppTest

from pathlib import Path

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
PAGES = ["home", "explore", "predict", "batch", "groups", "performance", "whatif", "assistant_page"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    if page != "home":
        at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, [e.message for e in at.exception]


def test_predict_form_submission():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("app_pages/predict.py").run()
    at.button[-1].click().run()  # the form's Predict button
    assert not at.exception, [e.message for e in at.exception]
    assert any("Predicted final grade" in m.label for m in at.metric)


def test_batch_demo_file():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("app_pages/batch.py").run()
    at.checkbox[0].check().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("Scored" in s.value for s in at.success)


def test_assistant_chat_example_button():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("app_pages/assistant_page.py").run()
    at.button(key="ex0").click().run()
    assert not at.exception, [e.message for e in at.exception]
