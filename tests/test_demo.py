"""Regression tests for the discussion examples and the input edge cases."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from studentrisk.service import ProjectService
from studentrisk.assistant import Assistant
from studentrisk.validation import grade_metrics, read_csv_flexible, scored_frame

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.mark.parametrize("phrase", ["failures = 2", "exactly two past failures", "2 previous failures",
                                     "failures equal to 2", "failures 2"])
def test_exact_failures(phrase):
    ans = Assistant(ProjectService(), use_claude=False).ask(f"How many students with {phrase} are high risk?")
    assert ans.tool_calls[-1]["result"]["conditions"]["failures"] == "==2"
    assert [c["result"]["students"] for c in ans.tool_calls] == [33, 22]
    assert "22" in ans.text


def test_math_two_failures():
    ans = Assistant(ProjectService(), use_claude=False).ask(
        "How many Math students with exactly two past failures are high risk?")
    assert [c["result"]["students"] for c in ans.tool_calls] == [17, 14]


@pytest.mark.parametrize("phrase,condition", [("more than 10 absences", ">10"), ("at least 10 absences", ">=10"),
                                              ("no absences", "==0")])
def test_absence_filters(phrase, condition):
    ans = Assistant(ProjectService(), use_claude=False).ask(f"How many students with {phrase} are high risk?")
    assert ans.tool_calls[-1]["result"]["conditions"]["absences"] == condition


def test_reupload_and_optional_grade_validation():
    raw = pd.DataFrame({"row": ["original"]*6, "input_row": range(6), "G3": ["abc", "12", None, 25, 9.5, 0]})
    svc = ProjectService()
    pred = svc.predict(svc.data.head(6), "early")
    scored = scored_frame(raw, pred)
    assert scored["input_input_row"].eq("original").all()
    assert scored.row.tolist() == list(range(1, 7))
    n, acc, mae = grade_metrics(scored)
    assert n == 2 and 0 <= acc <= 1 and mae >= 0
    assert grade_metrics(scored.head(1)) == (0, None, None)
    again = scored_frame(scored, pred)
    assert again.columns.is_unique
    assert again["predicted_G3"].equals(pred["predicted_G3"])


@pytest.mark.parametrize("csv", ["age, age\n15,17", "age,age\n15,17", "age,sex\n15,M,extra"])
def test_malformed_csv(csv):
    with pytest.raises(ValueError):
        read_csv_flexible(csv)


def test_modes_retain_selected_grades():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.switch_page("app_pages/predict.py").run()
    at.radio[1].set_value("A real record from the test set").run()
    at.number_input[0].set_value(0).run()
    at.button[0].click().run()
    at.radio[0].set_value("midyear").run()
    assert not at.exception
    assert [n.value for n in at.number_input if n.label in ("G1","G2")] == [7, 8]
    at.button[-1].click().run()
    assert any(m.value == "7.9 / 20" for m in at.metric)


def test_prediction_demo_record():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.switch_page("app_pages/predict.py").run()
    at.radio[1].set_value("A real record from the test set").run()
    at.button[0].click().run()
    for mode, grade in (("early", "10.6"), ("midyear", "11.9")):
        at.radio[0].set_value(mode).run()
        at.button[-1].click().run()
        assert not at.exception
        assert any(m.value == f"{grade} / 20" for m in at.metric)


@pytest.mark.parametrize("question,counts", [
    ("How many female students are high risk?", [591, 125]),
    ("How many students are not high risk?", [814]),
    ("What percentage of GP school students failed?", [772, 145]),
    ("How many students have internet and are high risk?", [827, 172]),
    ("How many students are high risk?", [230]),
])
def test_every_condition_is_applied(question, counts):
    ans = Assistant(ProjectService(), use_claude=False).ask(question)
    assert [c["result"]["students"] for c in ans.tool_calls] == counts


@pytest.mark.parametrize("question", [
    "How many left-handed students are high risk?",
    "How many female or rural students are high risk?",
    "How many female and male students are high risk?",
    "How many teachers are there?",
    "How accurate is the model for female students?",
])
def test_unknown_conditions_are_refused_not_dropped(question):
    ans = Assistant(ProjectService(), use_claude=False).ask(question)
    assert ans.tool_calls == [], ans.text
