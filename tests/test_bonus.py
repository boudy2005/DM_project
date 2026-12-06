"""Bonus tasks: assistant grounding (verified against ground truth) and what-if analysis."""
from types import SimpleNamespace

import numpy as np
import pytest

from studentrisk import config as C
from studentrisk.assistant import Assistant, ClaudeEngine, Toolbox
from studentrisk.assistant_checks import run_checks
from studentrisk.service import ProjectService


@pytest.fixture(scope="module")
def svc():
    return ProjectService()


@pytest.fixture(scope="module")
def assistant(svc):
    return Assistant(svc, use_claude=False)


# ----------------------------------------------------------------- assistant
def test_assistant_answers_match_ground_truth(assistant):
    res = run_checks(assistant)
    assert res.question.nunique() >= 3
    missing = res[~res.found_in_answer]
    assert missing.empty, missing.to_string()


def test_assistant_refuses_out_of_scope(assistant):
    ans = assistant.ask("What will the weather be in Cairo tomorrow?")
    assert ans.tool_calls == []
    assert "only this project's data" in ans.text


def test_assistant_every_factual_answer_has_evidence(assistant):
    for q in ["average grade by sex", "describe the clusters", "how accurate is the mid-year model?"]:
        assert assistant.ask(q).tool_calls, q


def test_assistant_prediction_uses_real_model(assistant, svc):
    ans = assistant.ask("What would the model predict for a student with failures 2 and higher no?")
    call = ans.tool_calls[0]
    assert call["tool"] == "predict_scenario"
    base = svc.typical_student("early")
    direct = svc.predict_one({**base, "failures": 2, "higher": "no"}, "early")
    assert call["result"]["with_changes"]["p_High"] == round(direct["p_High"], 3)


def test_toolbox_rejects_unknown_columns(svc):
    with pytest.raises(ValueError):
        Toolbox(svc).group_statistics("not_a_column")


def _block(**kw):
    return SimpleNamespace(**kw)


class FakeClient:
    """Mimics the Anthropic client: first asks for a tool, then answers from it."""

    def __init__(self):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            return _block(stop_reason="tool_use", content=[
                _block(type="tool_use", id="t1", name="group_statistics", input={"group_by": "studytime"})])
        tool_result = kw["messages"][-1]["content"][0]
        assert tool_result["type"] == "tool_result" and "mean_G3" in tool_result["content"]
        return _block(stop_reason="end_turn", content=[_block(type="text", text="Grounded answer.")])


def test_claude_engine_tool_loop(svc):
    fake = FakeClient()
    eng = ClaudeEngine(Toolbox(svc), client=fake)
    ans = eng.answer("Average grade by study time?")
    assert ans.text == "Grounded answer."
    assert ans.tool_calls[0]["tool"] == "group_statistics"
    req = fake.calls[0]
    assert req["model"] == "claude-opus-5-5" and req["tools"]


# ------------------------------------------------------------------- what-if
def test_whatif_runs_real_model_and_reports_changes(svc):
    base = svc.typical_student("early")
    res = svc.what_if(base, {"failures": 3, "higher": "no"}, "early")
    assert res["changes"] == {"failures": (base["failures"], 3), "higher": (base["higher"], "no")}
    assert res["modified"]["p_High"] > res["original"]["p_High"]


def test_whatif_no_change_is_identity(svc):
    base = svc.typical_student("midyear")
    res = svc.what_if(base, {}, "midyear")
    assert res["original"]["p_High"] == pytest.approx(res["modified"]["p_High"])


def test_midyear_grade_drop_raises_risk(svc):
    base = {**svc.typical_student("midyear"), "G1": 12, "G2": 12}
    res = svc.what_if(base, {"G2": 7}, "midyear")
    assert res["modified"]["risk_level"] == "High"
    assert res["modified"]["p_High"] > res["original"]["p_High"] + 0.3
    assert res["modified"]["predicted_G3"] < res["original"]["predicted_G3"]


def test_sweep_covers_full_range(svc):
    sw = svc.sweep(svc.typical_student("early"), "studytime", "early")
    assert list(sw.studytime) == [1, 2, 3, 4]
    sw = svc.sweep(svc.typical_student("early"), "higher", "early")
    assert list(sw.higher) == ["yes", "no"]


def test_population_whatif(svc):
    sub = svc.data[svc.data.failures > 0]
    r = svc.population_what_if(lambda X: X.assign(higher="yes"), "early", subset=sub)
    assert r["n"] == len(sub)
    assert sum(r["before"].values()) == sum(r["after"].values()) == len(sub)
