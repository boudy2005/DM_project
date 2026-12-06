"""Global and local, model-agnostic explanations.

Local explanation ("what pushed this prediction"): for each raw input feature
we replace the student's value with a typical reference value (training median
or mode) and measure how much the predicted probability of High risk (or the
predicted grade) changes. A positive contribution means the student's actual
value *raises* the predicted risk compared with a typical student.
This works for any model, uses only the deployed pipeline, and is cheap
(one batched prediction).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C


def reference_profile(train: pd.DataFrame, features: list[str]) -> dict:
    ref = {}
    for f in features:
        s = train[f]
        ref[f] = s.mode().iloc[0] if C.SCHEMA[f]["type"] == "cat" else float(s.median())
    return ref


def local_explanation(model, row: pd.DataFrame, reference: dict, target: str = "high_risk") -> pd.DataFrame:
    """row: one-row DataFrame with the model's raw input columns."""
    features = list(row.columns)
    variants = [row.copy()]
    for f in features:
        v = row.copy()
        v[f] = reference[f]
        v[f] = v[f].astype(row[f].dtype) if C.SCHEMA[f]["type"] != "cat" else v[f]
        variants.append(v)
    batch = pd.concat(variants, ignore_index=True)
    if target == "high_risk":
        out = model.predict_proba(batch)[:, list(model.classes_).index(0)]
    else:
        out = np.clip(model.predict(batch), 0, 20)
    base = out[0]
    rows = []
    for i, f in enumerate(features, start=1):
        if str(row[f].iloc[0]) == str(reference[f]) or (
            C.SCHEMA[f]["type"] != "cat" and float(row[f].iloc[0]) == float(reference[f])
        ):
            continue
        rows.append({
            "feature": f,
            "student_value": row[f].iloc[0],
            "typical_value": reference[f],
            "contribution": base - out[i],
        })
    res = pd.DataFrame(rows, columns=["feature", "student_value", "typical_value", "contribution"])
    if len(res):
        res = res.reindex(res["contribution"].abs().sort_values(ascending=False).index)
    return res.reset_index(drop=True)


def global_importance(model, X: pd.DataFrame, y, scoring: str, n_repeats: int = 20) -> pd.DataFrame:
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats,
                               random_state=C.RANDOM_STATE, n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def explanation_sentence(expl: pd.DataFrame, target: str = "high_risk", top: int = 3) -> str:
    if expl.empty:
        return "This student's inputs are all close to a typical student, so no single factor stands out."
    unit = "percentage points of High-risk probability" if target == "high_risk" else "grade points"
    scale = 100 if target == "high_risk" else 1
    parts = []
    for _, r in expl.head(top).iterrows():
        direction = "raises" if r.contribution > 0 else "lowers"
        parts.append(f"**{r.feature} = {r.student_value}** (typical {r.typical_value}) "
                     f"{direction} it by {abs(r.contribution) * scale:.1f}")
    noun = "the risk estimate" if target == "high_risk" else "the predicted grade"
    return f"Main drivers of {noun} ({unit}): " + "; ".join(parts) + "."
