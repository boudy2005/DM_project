"""Verification of assistant answers against independently computed ground truth.

Each check asks the assistant a question, then recomputes the expected numbers
directly from the raw data / saved artifacts (without using the Toolbox) and
confirms that those numbers appear in the answer. Used by the test-suite and
by the "Verify" panel of the assistant page.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config as C
from .data import load_combined


def _ground_truth():
    df = load_combined()
    with open(C.ARTIFACTS_DIR / "metrics.json") as f:
        metrics = json.load(f)
    profiles = pd.read_csv(C.ARTIFACTS_DIR / "cluster_profiles.csv")
    imp = pd.read_csv(C.ARTIFACTS_DIR / "feature_importance_early.csv")
    return df, metrics, profiles, imp


def build_checks() -> list[dict]:
    df, metrics, profiles, imp = _ground_truth()
    high = int((df.G3 < 10).sum())
    st = df.groupby("studytime").G3.mean().round(2)
    fail = df[df.failures >= 1]
    fail_high = int((fail.G3 < 10).sum())
    e = metrics["modes"]["early"]
    worst = profiles.sort_values("high_risk_rate", ascending=False).iloc[0]
    rho = round(df.absences.corr(df.G3, method="spearman"), 3)
    higher = df.groupby("higher").G3.mean().round(2)
    twice = df[df.failures.eq(2)]
    return [
        {"question": "How many students with exactly two past failures are high risk?",
         "expected": {"exactly two failures": f"{len(twice)} records",
                      "of them high risk": f"{(twice.G3 < 10).sum()} of them"},
         "how": "raw_df[failures == 2], then count G3 below 10"},
        {"question": "How many students are in the dataset and how many are high risk?",
         "expected": {"records": str(len(df)), "High-risk count": str(high),
                      "High-risk share": f"{100 * high / len(df):.1f}%"},
         "how": "len(df); (G3 < 10).sum() on the raw combined CSVs"},
        {"question": "What is the average final grade by study time?",
         "expected": {f"studytime {k} mean G3": f"{v:.2f}" for k, v in st.items()},
         "how": "raw_df.groupby('studytime').G3.mean()"},
        {"question": "Which model performed best?",
         "expected": {"early best classifier": e["best_classifier"],
                      "early test macro-F1": f"{e['best_classifier_test']['macro_f1']:.3f}",
                      "mid-year best classifier": metrics["modes"]["midyear"]["best_classifier"]},
         "how": "artifacts/metrics.json written by the training run"},
        {"question": "How many students with past failures are high risk?",
         "expected": {"records with failures": str(len(fail)), "of them High risk": str(fail_high)},
         "how": "raw_df[failures >= 1]; (G3 < 10).sum()"},
        {"question": "Describe the student clusters",
         "expected": {"k": str(len(profiles)), "highest-risk cluster": str(worst["name"]),
                      "its size": str(int(worst["size"]))},
         "how": "artifacts/cluster_profiles.csv"},
        {"question": "What is the correlation between absences and final grade?",
         "expected": {"Spearman": f"{rho:+.3f}"},
         "how": "raw_df.absences.corr(raw_df.G3, method='spearman')"},
        {"question": "What are the most important factors for risk?",
         "expected": {"top feature": imp.iloc[0]["feature"]},
         "how": "artifacts/feature_importance_early.csv"},
        {"question": "Do students who want higher education get better grades?",
         "expected": {"higher=yes mean G3": f"{higher['yes']:.2f}", "higher=no mean G3": f"{higher['no']:.2f}"},
         "how": "raw_df.groupby('higher').G3.mean()"},
    ]


def run_checks(assistant) -> pd.DataFrame:
    rows = []
    for chk in build_checks():
        ans = assistant.ask(chk["question"])
        text = ans.text.replace("**", "")
        for label, value in chk["expected"].items():
            rows.append({"question": chk["question"], "fact": label, "expected": value,
                         "found_in_answer": value in text, "ground_truth_source": chk["how"],
                         "tools_used": ", ".join(c["tool"] for c in ans.tool_calls)})
    return pd.DataFrame(rows)
