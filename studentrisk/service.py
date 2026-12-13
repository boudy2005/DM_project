"""Runtime service: loads trained artifacts once and exposes prediction,
explanation and what-if helpers. Used by the Streamlit app, the assistant and
the tests, so every consumer runs exactly the same models and preprocessing.
"""
from __future__ import annotations

import json
from functools import cached_property

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .explain import explanation_sentence, local_explanation


class ArtifactsMissing(RuntimeError):
    pass


class ProjectService:
    def __init__(self):
        needed = [C.MODELS_DIR / f"classifier_{m}.joblib" for m in C.MODES] + [
            C.ARTIFACTS_DIR / "metrics.json", C.DATA_PROCESSED / "students_enriched.csv"]
        missing = [str(p.name) for p in needed if not p.exists()]
        if missing:
            raise ArtifactsMissing(
                f"Missing trained artifacts: {missing}. Run `python -m studentrisk.train` first.")

    # ------------------------------------------------------------------ data
    @cached_property
    def data(self) -> pd.DataFrame:
        return pd.read_csv(C.DATA_PROCESSED / "students_enriched.csv")

    @cached_property
    def metrics(self) -> dict:
        with open(C.ARTIFACTS_DIR / "metrics.json") as f:
            return json.load(f)

    @cached_property
    def references(self) -> dict:
        with open(C.ARTIFACTS_DIR / "reference_profiles.json") as f:
            return json.load(f)

    @cached_property
    def cluster_profiles(self) -> pd.DataFrame:
        return pd.read_csv(C.ARTIFACTS_DIR / "cluster_profiles.csv")

    def importance(self, mode: str, task: str = "cls") -> pd.DataFrame:
        suffix = "" if task == "cls" else "reg_"
        return pd.read_csv(C.ARTIFACTS_DIR / f"feature_importance_{suffix}{mode}.csv")

    def test_predictions(self, mode: str) -> pd.DataFrame:
        return pd.read_csv(C.ARTIFACTS_DIR / f"test_predictions_{mode}.csv")

    # ---------------------------------------------------------------- models
    @cached_property
    def classifiers(self) -> dict:
        return {m: joblib.load(C.MODELS_DIR / f"classifier_{m}.joblib") for m in C.MODES}

    @cached_property
    def regressors(self) -> dict:
        return {m: joblib.load(C.MODELS_DIR / f"regressor_{m}.joblib") for m in C.MODES}

    @cached_property
    def clusterer(self) -> dict:
        model = joblib.load(C.MODELS_DIR / "clusterer.joblib")
        # Display names are kept with the saved metrics; the fitted pipeline is used as trained.
        model["names"] = {int(k): v for k, v in self.metrics["clustering"]["names"].items()}
        return model

    # ------------------------------------------------------------ prediction
    def predict(self, X: pd.DataFrame, mode: str) -> pd.DataFrame:
        """X must already be validated (see validation.clean_and_validate)."""
        feats = C.MODES[mode]["features"]
        X = X[feats]
        clf, reg = self.classifiers[mode], self.regressors[mode]
        proba = clf.predict_proba(X)
        classes = list(clf.classes_)
        out = pd.DataFrame(index=X.index)
        for j, lab in enumerate(C.RISK_LABELS):
            out[f"p_{lab}"] = proba[:, classes.index(j)]
        out["risk_level"] = [C.RISK_LABELS[int(c)] for c in clf.predict(X)]
        out["predicted_G3"] = np.clip(reg.predict(X), 0, 20).round(1)
        cl = self.clusterer
        labels = cl["pipeline"].predict(X[C.CLUSTER_FEATURES])
        out["cluster"] = labels
        out["cluster_name"] = [cl["names"][int(k)] if int(k) in cl["names"] else cl["names"][str(int(k))]
                               for k in labels]
        return out

    def predict_one(self, record: dict | pd.DataFrame, mode: str) -> dict:
        X = record if isinstance(record, pd.DataFrame) else pd.DataFrame([record])
        return self.predict(X, mode).iloc[0].to_dict()

    def explain(self, row: pd.DataFrame, mode: str, target: str = "high_risk"):
        model = self.classifiers[mode] if target == "high_risk" else self.regressors[mode]
        row = row[C.MODES[mode]["features"]]
        expl = local_explanation(model, row, self.references[mode], target=target)
        return expl, explanation_sentence(expl, target)

    def typical_student(self, mode: str) -> dict:
        """A realistic default record: the training reference profile (median / mode)."""
        ref = dict(self.references[mode])
        for k, v in ref.items():
            if C.SCHEMA[k]["type"] == "int":
                ref[k] = int(round(float(v)))
        return ref

    # -------------------------------------------------------------- what-if
    def what_if(self, base: dict, changes: dict, mode: str) -> dict:
        """Run the real models on the original and modified record."""
        modified = {**base, **changes}
        X = pd.DataFrame([base, modified])
        res = self.predict(X, mode)
        return {"original": res.iloc[0].to_dict(), "modified": res.iloc[1].to_dict(),
                "changes": {k: (base.get(k), v) for k, v in changes.items() if base.get(k) != v}}

    def sweep(self, base: dict, feature: str, mode: str) -> pd.DataFrame:
        """Vary one feature over its whole valid range, holding the rest fixed."""
        spec = C.SCHEMA[feature]
        values = spec["values"] if spec["type"] == "cat" else list(
            range(spec["min"], spec["max"] + 1) if spec["max"] - spec["min"] <= 25
            else np.unique(np.linspace(spec["min"], spec["max"], 26).round().astype(int)))
        X = pd.DataFrame([{**base, feature: v} for v in values])
        res = self.predict(X, mode)
        res.insert(0, feature, values)
        return res

    def population_what_if(self, changes_fn, mode: str, subset: pd.DataFrame | None = None) -> dict:
        """Apply a change to a group of real students and compare predicted risk mix."""
        d = (subset if subset is not None else self.data).copy()
        X0 = d[C.MODES[mode]["features"]]
        X1 = changes_fn(X0.copy())
        p0, p1 = self.predict(X0, mode), self.predict(X1, mode)
        return {
            "n": len(d),
            "before": p0["risk_level"].value_counts().reindex(C.RISK_LABELS, fill_value=0).to_dict(),
            "after": p1["risk_level"].value_counts().reindex(C.RISK_LABELS, fill_value=0).to_dict(),
            "mean_p_high_before": float(p0["p_High"].mean()),
            "mean_p_high_after": float(p1["p_High"].mean()),
            "mean_G3_before": float(p0["predicted_G3"].mean()),
            "mean_G3_after": float(p1["predicted_G3"].mean()),
        }
