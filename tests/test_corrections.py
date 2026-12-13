"""Checks for the data-quality corrections: optional grades, profile keys, group names, PR-AUC, API fallback."""
import anthropic
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from studentrisk import config as C
from studentrisk.assistant import Assistant
from studentrisk.data import load_combined
from studentrisk.modeling import high_risk_average_precision
from studentrisk.service import ProjectService
from studentrisk.validation import grade_metrics

GROUP_SIZES = {"No higher-ed plans": 89, "Lower alcohol use": 596,
               "Higher social and alcohol use": 249, "Receiving school support": 110}


@pytest.fixture(scope="module")
def svc():
    return ProjectService()


def scored(values):
    return pd.DataFrame({"G3": values, "predicted_risk": "Medium", "predicted_G3": 11.0})


@pytest.mark.parametrize("value", [0, 11, 20, "11", " 12 ", 12.0])
def test_valid_grade_is_used(value):
    assert grade_metrics(scored([value]))[0] == 1


@pytest.mark.parametrize("value", [None, float("nan"), "", "abc", "12,5", 9.5, "9.5", -1, 21, float("inf"), True])
def test_invalid_grade_is_ignored(value):
    assert grade_metrics(scored([value])) == (0, None, None)


def test_only_valid_rows_are_evaluated():
    n, accuracy, mae = grade_metrics(scored([11, "abc", None, 25, 9.5, 13]))
    assert (n, accuracy, mae) == (2, 1.0, 1.0)


def test_profile_key_counts():
    df = load_combined()
    math, por = (df[df.subject == s] for s in ("Math", "Portuguese"))
    assert df.student_id.nunique() == 662
    assert len(set(math.student_id) & set(por.student_id)) == 366
    assert len(math.merge(por, on=C.IDENTITY_COLS)) == 382
    repeated = df.groupby(["subject", "student_id"]).size()
    assert repeated[repeated > 1].reset_index().student_id.nunique() == 11


def test_group_names_are_neutral_and_assignments_unchanged(svc):
    predicted = svc.predict(svc.data[C.FEATURES_EARLY], "early")
    assert predicted.cluster_name.value_counts().to_dict() == GROUP_SIZES
    assert predicted.cluster_name.tolist() == svc.data.cluster_name.tolist()
    assert dict(zip(svc.cluster_profiles["name"], svc.cluster_profiles["size"])) == GROUP_SIZES


@pytest.mark.parametrize("mode", list(C.MODES))
def test_average_precision_comes_from_saved_predictions(svc, mode):
    predictions = svc.test_predictions(mode)
    ap, share = high_risk_average_precision(predictions)
    assert ap == average_precision_score(predictions.risk_level == "High", predictions.p_High)
    assert share == pytest.approx(46 / 209)
    assert ap > share


class UnreachableClient:
    def __init__(self):
        def create(**_):
            raise anthropic.APIConnectionError(request=None)
        self.beta = type("Beta", (), {"messages": type("Messages", (), {"create": staticmethod(create)})})


def test_api_failure_falls_back_and_says_so(svc):
    answer = Assistant(svc, use_claude=True, client=UnreachableClient()).ask(
        "How many students are in the dataset and how many are high risk?")
    assert answer.engine == "grounded"
    assert answer.text.startswith("_(AI service unavailable")
    assert "230" in answer.text
