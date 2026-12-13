"""Smart Data Mining Assistant (Bonus Task 1).

Every answer is computed from the project's real data, trained models and
mined clusters through a small set of *tools*. Nothing is pre-written: the
numbers come from pandas / the saved models at question time.

Two engines share the same tools:
  * GroundedEngine  - deterministic intent router (no API key needed). Default.
  * ClaudeEngine    - Claude (Anthropic API) decides which tools to call and
                      writes the answer from the tool results only. Enabled
                      when ANTHROPIC_API_KEY is configured.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .service import ProjectService

# ---------------------------------------------------------------------------
# Vocabulary: natural-language words -> dataset columns
# ---------------------------------------------------------------------------
SYNONYMS: dict[str, list[str]] = {
    "studytime": ["study time", "studytime", "studying", "study hours", "hours of study", "study"],
    "failures": ["failures", "failure", "failed classes", "past failures", "previous failures", "repeated"],
    "absences": ["absences", "absence", "absent", "attendance", "missed school"],
    "goout": ["going out", "goout", "go out", "goes out", "friends"],
    "freetime": ["free time", "freetime", "leisure"],
    "Dalc": ["workday alcohol", "weekday alcohol", "dalc", "daily alcohol"],
    "Walc": ["weekend alcohol", "walc", "alcohol", "drinking", "drink"],
    "famrel": ["family relationship", "family relation", "famrel", "family quality"],
    "health": ["health"],
    "traveltime": ["travel time", "traveltime", "commute"],
    "Medu": ["mother's education", "mother education", "mothers education", "medu", "mom education"],
    "Fedu": ["father's education", "father education", "fathers education", "fedu", "dad education"],
    "Mjob": ["mother's job", "mother job", "mjob", "mothers job"],
    "Fjob": ["father's job", "father job", "fjob", "fathers job"],
    "higher": ["higher education", "university", "higher", "college plans", "wants higher"],
    "internet": ["internet"],
    "romantic": ["romantic", "relationship", "dating", "boyfriend", "girlfriend"],
    "schoolsup": ["school support", "schoolsup", "extra support", "educational support"],
    "famsup": ["family support", "famsup"],
    "paid": ["paid classes", "paid", "tutoring", "private lessons"],
    "activities": ["activities", "extracurricular", "extra-curricular"],
    "nursery": ["nursery"],
    "sex": ["sex", "gender", "male", "female", "boys", "girls"],
    "age": ["age", "older", "younger"],
    "address": ["address", "urban", "rural"],
    "famsize": ["family size", "famsize"],
    "Pstatus": ["parents together", "parents apart", "pstatus", "parental status", "parents' status"],
    "school": ["school", "gabriel pereira", "mousinho", "gp", "ms"],
    "reason": ["reason", "why chose", "school choice"],
    "guardian": ["guardian"],
    "subject": ["subject", "math", "mathematics", "portuguese", "course"],
    "cluster_name": ["cluster", "group", "segment", "persona"],
    "G1": ["g1", "first period", "first-period", "period 1"],
    "G2": ["g2", "second period", "second-period", "period 2"],
    "G3": ["g3", "final grade", "final mark", "grade", "grades", "score", "performance"],
}

GROUPABLE = [c for c in SYNONYMS if c not in ("G3",)]


def find_columns(text: str) -> list[str]:
    """Columns mentioned in text, ordered by first appearance, longest phrase wins."""
    t = " " + text.lower() + " "
    hits: list[tuple[int, int, str]] = []
    for col, words in SYNONYMS.items():
        for w in words:
            for m in re.finditer(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t):
                hits.append((m.start(), -len(w), col))
    hits.sort()
    seen, cols, covered = set(), [], []
    for start, neg_len, col in hits:
        end = start - neg_len
        if any(s <= start < e for s, e in covered):
            continue
        covered.append((start, end))
        if col not in seen:
            seen.add(col)
            cols.append(col)
    return cols


# ---------------------------------------------------------------------------
# Tools (shared by both engines)
# ---------------------------------------------------------------------------
class Toolbox:
    def __init__(self, svc: ProjectService):
        self.svc = svc
        self.df = svc.data

    # -- 1
    def dataset_overview(self) -> dict:
        d = self.df
        risk = d["risk_level"].value_counts().reindex(C.RISK_LABELS)
        return {
            "rows": len(d),
            "profile_keys": int(d["student_id"].nunique()),
            "rows_by_subject": d["subject"].value_counts().to_dict(),
            "schools": d["school"].value_counts().to_dict(),
            "n_attributes": len(C.FEATURES_EARLY) - 1 + 3,
            "mean_final_grade_G3": round(float(d["G3"].mean()), 2),
            "median_final_grade_G3": float(d["G3"].median()),
            "pass_rate": round(float(d["passed"].mean()), 3),
            "risk_counts": risk.to_dict(),
            "risk_share": (risk / len(d)).round(3).to_dict(),
            "students_with_G3_zero": int((d["G3"] == 0).sum()),
            "risk_definition": "High = G3 0-9 (fail), Medium = G3 10-13, Low = G3 14-20",
            "source": "UCI Student Performance (Cortez & Silva, 2008), math + Portuguese files combined",
        }

    # -- 2
    def group_statistics(self, group_by: str, subject: str | None = None) -> dict:
        if group_by not in self.df.columns:
            raise ValueError(f"Unknown column '{group_by}'. Valid: {', '.join(GROUPABLE)}")
        d = self.df if not subject else self.df[self.df["subject"] == subject]
        g = d.groupby(group_by).agg(
            students=("G3", "size"), mean_G3=("G3", "mean"), pass_rate=("passed", "mean"),
            high_risk_rate=("risk_level", lambda s: (s == "High").mean()))
        g = g.round({"mean_G3": 2, "pass_rate": 3, "high_risk_rate": 3})
        return {"group_by": group_by, "subject_filter": subject or "both",
                "description": C.SCHEMA.get(group_by, {}).get("desc", group_by),
                "table": g.reset_index().to_dict(orient="records")}

    # -- 3
    def correlation(self, feature: str, target: str = "G3") -> dict:
        d = self.df.copy()
        for col in (feature, target):
            if col not in d.columns:
                raise ValueError(f"Unknown column '{col}'")
            if not pd.api.types.is_numeric_dtype(d[col]):
                if set(d[col].unique()) <= {"yes", "no"}:
                    d[col] = (d[col] == "yes").astype(int)
                else:
                    raise ValueError(f"'{col}' is nominal - use group_statistics instead of correlation")
        return {"feature": feature, "target": target,
                "pearson": round(float(d[feature].corr(d[target])), 3),
                "spearman": round(float(d[feature].corr(d[target], method="spearman")), 3),
                "n": len(d)}

    # -- 4
    def model_performance(self, mode: str = "early") -> dict:
        m = self.svc.metrics["modes"][mode]
        t = m["best_classifier_test"]
        r = m["best_regressor_test"]
        return {
            "mode": m["label"],
            "best_classifier": m["best_classifier"],
            "classifier_test": {k: round(t[k], 3) for k in
                                ("accuracy", "balanced_accuracy", "macro_f1", "high_risk_recall",
                                 "high_risk_precision", "roc_auc_ovr")},
            "baseline_classifier_test_macro_f1": round(m["baseline_classifier_test"]["macro_f1"], 3),
            "all_tuned_classifiers_cv": [
                {"model": x["model"], "cv_macro_f1": round(x["cv_macro_f1"], 3),
                 "cv_high_risk_recall": round(x["cv_high_risk_recall"], 3),
                 "test_macro_f1": round(x["test"]["macro_f1"], 3)} for x in m["tuned_classifiers"]],
            "best_regressor": m["best_regressor"],
            "regressor_test": {k: round(r[k], 3) for k in ("rmse", "mae", "r2", "within_2_points")},
            "baseline_regressor_test_rmse": round(m["baseline_regressor_test"]["rmse"], 3),
            "test_set_size": self.svc.metrics["n_test"],
            "evaluation": "held-out 20% test set, grouped by reconstructed profile key with zero key overlap",
        }

    # -- 5
    def feature_importance(self, mode: str = "early", task: str = "classification", top_n: int = 8) -> dict:
        imp = self.svc.importance(mode, "cls" if task == "classification" else "reg").head(int(top_n))
        return {"mode": C.MODES[mode]["label"], "task": task,
                "method": "permutation importance on the held-out test set "
                          + ("(drop in macro-F1)" if task == "classification" else "(increase in RMSE)"),
                "features": imp.round(4).to_dict(orient="records")}

    # -- 6
    def cluster_summary(self) -> dict:
        p = self.svc.cluster_profiles
        cols = ["cluster", "name", "description", "size", "share", "mean_G3", "pass_rate", "high_risk_rate",
                "studytime", "failures", "absences", "goout", "Walc", "higher", "schoolsup"]
        cm = self.svc.metrics["clustering"]
        return {"algorithm": "K-Means on 17 standardised behaviour features (no grades)",
                "k": cm["k"], "silhouette": round(cm["silhouette_kmeans"], 3),
                "agreement_with_hierarchical_ARI": round(cm["ari_kmeans_vs_agglomerative"], 3),
                "clusters": p[cols].round(3).to_dict(orient="records")}

    # -- 7
    def filter_students(self, conditions: dict) -> dict:
        """conditions: {column: value} or {column: '>=2'} / '<5' / '!=no'."""
        d = self.df
        mask = pd.Series(True, index=d.index)
        applied = {}
        for col, cond in conditions.items():
            if col not in d.columns:
                raise ValueError(f"Unknown column '{col}'")
            cond_s = str(cond).strip()
            m = re.match(r"^(>=|<=|!=|>|<|==|=)?\s*(.+)$", cond_s)
            op, val = (m.group(1) or "=="), m.group(2).strip()
            col_s = d[col]
            numeric = pd.api.types.is_numeric_dtype(col_s)
            v = float(val) if numeric else val
            ops = {"==": col_s == v, "=": col_s == v, "!=": col_s != v}
            if numeric:
                ops.update({">=": col_s >= v, "<=": col_s <= v, ">": col_s > v, "<": col_s < v})
            if op not in ops:
                raise ValueError(f"Operator {op} not valid for {col}")
            mask &= ops[op]
            applied[col] = f"{op}{val}"
        s = d[mask]
        if len(s) == 0:
            return {"conditions": applied, "students": 0}
        return {"conditions": applied, "students": int(len(s)), "share_of_dataset": round(len(s) / len(d), 3),
                "mean_G3": round(float(s["G3"].mean()), 2), "pass_rate": round(float(s["passed"].mean()), 3),
                "high_risk_rate": round(float((s["risk_level"] == "High").mean()), 3),
                "overall_mean_G3": round(float(d["G3"].mean()), 2),
                "overall_high_risk_rate": round(float((d["risk_level"] == "High").mean()), 3)}

    # -- 8
    def predict_scenario(self, changes: dict, mode: str = "early") -> dict:
        """Prediction for a typical student with some attributes changed."""
        from .validation import validate_single

        base = self.svc.typical_student(mode)
        unknown = [k for k in changes if k not in base]
        if unknown:
            raise ValueError(f"Not model inputs for this mode: {unknown}")
        X, rep = validate_single({**base, **changes}, mode)
        if not rep.ok or rep.row_issues:
            raise ValueError("; ".join(f"{i['column']}: {i['problem']}" for i in rep.row_issues) or rep.errors)
        res = self.svc.what_if(base, {k: X.iloc[0][k] for k in changes}, mode)
        fmt = lambda r: {"risk_level": r["risk_level"], "p_High": round(r["p_High"], 3),
                         "p_Medium": round(r["p_Medium"], 3), "p_Low": round(r["p_Low"], 3),
                         "predicted_G3": round(r["predicted_G3"], 1), "cluster": r["cluster_name"]}
        return {"mode": C.MODES[mode]["label"], "changed": {k: str(v) for k, v in changes.items()},
                "typical_student": fmt(res["original"]), "with_changes": fmt(res["modified"]),
                "note": "Model association, not causation."}

    # -- 9
    def risk_thresholds(self) -> dict:
        return {"High": "G3 0-9: fails the year (Portuguese pass mark is 10/20; Erasmus grade F)",
                "Medium": "G3 10-13: passes but close to the line (Erasmus D-C)",
                "Low": "G3 14-20: comfortably passes (Erasmus B-A)",
                "distribution": self.df["risk_level"].value_counts().reindex(C.RISK_LABELS).to_dict()}

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "call":
            raise ValueError(f"Unknown tool {name}")
        return fn(**args)


TOOL_SCHEMAS = [
    {"name": "dataset_overview", "description": "Size of the dataset, subjects, schools, average final grade, pass rate and how many students are in each risk level.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "group_statistics", "description": "For each value of one column: number of students, mean final grade G3, pass rate and High-risk rate. Use to compare groups (e.g. by studytime, sex, higher, cluster_name).",
     "input_schema": {"type": "object", "properties": {
         "group_by": {"type": "string", "enum": GROUPABLE},
         "subject": {"type": "string", "enum": ["Math", "Portuguese"], "description": "Optional filter"}},
         "required": ["group_by"], "additionalProperties": False}},
    {"name": "correlation", "description": "Pearson and Spearman correlation between a numeric or yes/no column and a target (default G3).",
     "input_schema": {"type": "object", "properties": {
         "feature": {"type": "string"}, "target": {"type": "string", "default": "G3"}},
         "required": ["feature"], "additionalProperties": False}},
    {"name": "model_performance", "description": "Held-out test metrics of the deployed classifier and regressor and the CV comparison of tuned models. mode 'early' = no prior grades, 'midyear' = uses G1 and G2.",
     "input_schema": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["early", "midyear"]}},
                      "required": ["mode"], "additionalProperties": False}},
    {"name": "feature_importance", "description": "Permutation feature importance of the deployed model on the test set.",
     "input_schema": {"type": "object", "properties": {
         "mode": {"type": "string", "enum": ["early", "midyear"]},
         "task": {"type": "string", "enum": ["classification", "regression"]},
         "top_n": {"type": "integer", "minimum": 1, "maximum": 30}},
         "required": ["mode"], "additionalProperties": False}},
    {"name": "cluster_summary", "description": "The K-Means student behaviour groups: names, sizes, mean grade, pass rate, High-risk rate and behaviour profile.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "filter_students", "description": "Statistics for students matching conditions, e.g. {\"failures\": \">=1\", \"higher\": \"no\"}. Values may start with >=, <=, >, <, != .",
     "input_schema": {"type": "object", "properties": {"conditions": {"type": "object", "additionalProperties": {"type": "string"}}},
                      "required": ["conditions"], "additionalProperties": False}},
    {"name": "predict_scenario", "description": "Run the real model on a typical student with some attributes changed, e.g. {\"studytime\": 4, \"absences\": 20}. Returns risk probabilities and predicted grade before/after.",
     "input_schema": {"type": "object", "properties": {
         "changes": {"type": "object"}, "mode": {"type": "string", "enum": ["early", "midyear"]}},
         "required": ["changes"], "additionalProperties": False}},
    {"name": "risk_thresholds", "description": "How the High / Medium / Low risk categories are defined and why.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
]


# ---------------------------------------------------------------------------
# Answer object
# ---------------------------------------------------------------------------
@dataclass
class Answer:
    text: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"tool":..., "args":..., "result":...}]
    table: pd.DataFrame | None = None
    engine: str = "grounded"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------------------
# Deterministic engine
# ---------------------------------------------------------------------------
class GroundedEngine:
    name = "Grounded engine (deterministic, no API key)"

    def __init__(self, toolbox: Toolbox):
        self.tb = toolbox

    def _run(self, calls: list, tool: str, **args):
        res = self.tb.call(tool, args)
        calls.append({"tool": tool, "args": args, "result": res})
        return res

    @staticmethod
    def _mode(q: str) -> str:
        return "midyear" if re.search(r"\bg1\b|\bg2\b|mid-?year|prior grade|period grade|with grades", q) else "early"

    def answer(self, question: str) -> Answer:
        q = question.lower().strip()
        calls: list[dict] = []
        cols = find_columns(q)
        try:
            return self._route(q, cols, calls)
        except ValueError as e:
            return Answer(f"I could not answer that from the project data: {e}", calls)

    def _route(self, q: str, cols: list[str], calls: list) -> Answer:
        filters, leftover = self._parse_conditions(q)
        # Conditions that only the counting route can apply.
        narrowing = [k for k in filters if k not in ("risk_level", "passed")]

        def cannot_narrow(allowed: tuple = ()) -> Answer | None:
            extra = [k for k in narrowing if k not in allowed]
            if not extra:
                return None
            what = ", ".join(f"{k} {filters[k]}" for k in extra)
            return Answer(f"I can count records for ({what}), but I cannot apply that restriction to this kind of "
                          "question, so I will not show whole-dataset figures as if they were filtered. "
                          "Try a \"How many ...\" question instead.", calls)

        # --- risk definition
        if re.search(r"threshold|how (is|are) (the )?risk|define|definition|categor", q) and "risk" in q:
            r = self._run(calls, "risk_thresholds")
            txt = ("**Risk levels are defined from the final grade G3 (0-20):**\n\n"
                   + "\n".join(f"- **{k}**: {v}" for k, v in r.items() if k != "distribution")
                   + "\n\nCounts in the data: " + ", ".join(f"{k} {v}" for k, v in r["distribution"].items()) + ".")
            return Answer(txt, calls)

        # --- model performance
        if re.search(r"best model|which model|accura|f1|precision|recall|rmse|r2|r\^2|auc|how (good|well|accurate)|performance of the model|model perform|evaluat", q):
            if refusal := cannot_narrow():
                return refusal
            modes = ["early", "midyear"] if not re.search(r"\bg1\b|\bg2\b|mid-?year|early", q) else [self._mode(q)]
            parts, rows = [], []
            for mode in modes:
                r = self._run(calls, "model_performance", mode=mode)
                t, g = r["classifier_test"], r["regressor_test"]
                parts.append(
                    f"**{r['mode']}** - best classifier: **{r['best_classifier']}** (chosen by cross-validation). "
                    f"On the held-out test set ({r['test_set_size']} records): macro-F1 **{t['macro_f1']:.3f}** "
                    f"(baseline {r['baseline_classifier_test_macro_f1']:.3f}), accuracy {t['accuracy']:.3f}, "
                    f"High-risk recall {t['high_risk_recall']:.3f}, ROC-AUC {t['roc_auc_ovr']:.3f}. "
                    f"Grade regression ({r['best_regressor']}): RMSE **{g['rmse']:.2f}** points "
                    f"(baseline {r['baseline_regressor_test_rmse']:.2f}), R2 {g['r2']:.3f}.")
                for x in r["all_tuned_classifiers_cv"]:
                    rows.append({"mode": mode, **x})
            return Answer("\n\n".join(parts), calls, pd.DataFrame(rows))

        # --- feature importance
        if re.search(r"important|importance|factor|driver|influenc|predictor|matter|affect", q) and not re.search(r"cluster|group", q):
            if refusal := cannot_narrow():
                return refusal
            mode = self._mode(q)
            task = "regression" if re.search(r"regress|grade prediction|predicted grade", q) else "classification"
            r = self._run(calls, "feature_importance", mode=mode, task=task, top_n=8)
            feats = r["features"]
            top = ", ".join(f"**{f['feature']}** ({f['importance']:.3f})" for f in feats[:5])
            return Answer(f"In the **{r['mode']}** model ({task}), the most important inputs by {r['method']} are: {top}.\n\n"
                          "Importance measures how much the model relies on a feature, not that the feature causes the grade.",
                          calls, pd.DataFrame(feats))

        # --- clusters
        if re.search(r"cluster|segment|persona|behaviou?r group|student group|groups of students|groups", q) and not re.search(r"\bby\b", q):
            if refusal := cannot_narrow():
                return refusal
            r = self._run(calls, "cluster_summary")
            cl = pd.DataFrame(r["clusters"])
            worst = cl.sort_values("high_risk_rate", ascending=False).iloc[0]
            best = cl.sort_values("high_risk_rate").iloc[0]
            lines = [f"- **{c['name']}** - {c['size']} records ({_pct(c['share'])}), mean G3 {c['mean_G3']:.2f}, "
                     f"High-risk rate {_pct(c['high_risk_rate'])}; {c['description']}." for c in r["clusters"]]
            txt = (f"K-Means found **{r['k']} behaviour groups** (silhouette {r['silhouette']:.3f}, ARI vs hierarchical "
                   f"{r['agreement_with_hierarchical_ARI']:.3f}):\n\n" + "\n".join(lines)
                   + f"\n\nHighest risk: **{worst['name']}** ({_pct(worst['high_risk_rate'])} High risk). "
                     f"Lowest risk: **{best['name']}** ({_pct(best['high_risk_rate'])}).")
            return Answer(txt, calls, cl)

        # --- correlation
        if re.search(r"correlat|relationship between|associated|association", q):
            if refusal := cannot_narrow():
                return refusal
            feats = [c for c in cols if c not in ("cluster_name", "G3")]
            target = "G3"
            if not feats:
                raise ValueError("name a numeric attribute, e.g. 'correlation between absences and final grade'")
            r = self._run(calls, "correlation", feature=feats[0], target=target)
            strength = abs(r["spearman"])
            word = "very weak" if strength < 0.1 else "weak" if strength < 0.3 else "moderate" if strength < 0.5 else "strong"
            sign = "negative" if r["spearman"] < 0 else "positive"
            return Answer(f"Correlation between **{feats[0]}** and **{target}** over {r['n']} records: Pearson "
                          f"**{r['pearson']:+.3f}**, Spearman **{r['spearman']:+.3f}** - a {word} {sign} association "
                          "(correlation is not causation).", calls)

        # --- what-if / prediction for a described student
        changes = self._parse_changes(q)
        if changes and not re.search(r"how many|number of|proportion|percentage", q) and re.search(r"predict|what if|what happens|would|if a student|student with|risk for", q):
            if refusal := cannot_narrow(tuple(changes)):
                return refusal
            mode = "midyear" if any(k in ("G1", "G2") for k in changes) else self._mode(q)
            r = self._run(calls, "predict_scenario", changes=changes, mode=mode)
            a, b = r["typical_student"], r["with_changes"]
            ch = ", ".join(f"{k} = {v}" for k, v in r["changed"].items())
            return Answer(
                f"Using the real **{r['mode']}** model on a typical student and changing **{ch}**:\n\n"
                f"- Typical student: {a['risk_level']} risk, P(High) {_pct(a['p_High'])}, predicted G3 {a['predicted_G3']}\n"
                f"- With the change: **{b['risk_level']} risk**, P(High) **{_pct(b['p_High'])}**, predicted G3 **{b['predicted_G3']}**\n\n"
                "This shows how the model's estimate responds; it does not prove the change would cause it.", calls)

        # --- filtered counts ("how many students with past failures are high risk?")
        comparative = re.search(r"better|worse|compare|comparison|differ|versus|\bvs\b|\bby\b", q)
        only_risk_overall = set(filters) == {"risk_level"} and re.search(r"dataset|data set|in total|overall|altogether", q)
        if filters and not comparative and not only_risk_overall and re.search(r"how many|number of|percent|proportion|share|rate|average|mean|what grade|grades? of", q):
            return self._refuse(leftover, calls) if leftover else self._filter_answer(calls, filters)

        # --- dataset overview / counts
        if re.search(r"how many|number of|dataset|data set|overview|summar|describe|size|records|rows|pass rate|failing|fail rate|percent|proportion|share", q) and not self._group_col(cols, q):
            if leftover and not comparative:
                return self._refuse(leftover, calls)
            if filters and not only_risk_overall and not comparative:
                return self._filter_answer(calls, filters)
            r = self._run(calls, "dataset_overview")
            rs = r["risk_share"]
            return Answer(
                f"The dataset has **{r['rows']} records** ({', '.join(f'{k}: {v}' for k, v in r['rows_by_subject'].items())}) "
                f"from **{r['profile_keys']} reconstructed profile keys** (not verified student IDs) in two schools. Mean final grade G3 = **{r['mean_final_grade_G3']}**/20, "
                f"pass rate (G3 >= 10) = **{_pct(r['pass_rate'])}**. Risk levels: High {r['risk_counts']['High']} ({_pct(rs['High'])}), "
                f"Medium {r['risk_counts']['Medium']} ({_pct(rs['Medium'])}), Low {r['risk_counts']['Low']} ({_pct(rs['Low'])}). "
                f"{r['students_with_G3_zero']} records have G3 = 0.", calls)

        # --- group comparison
        gcol = self._group_col(cols, q)
        if gcol:
            subject = "Math" if re.search(r"\bin math|for math|math students", q) and gcol != "subject" else \
                "Portuguese" if re.search(r"in portuguese|for portuguese|portuguese students", q) and gcol != "subject" else None
            if refusal := cannot_narrow((gcol, "subject")):
                return refusal
            if re.search(r"(?:average|mean) (?:age|absences|study ?time|failures)\b", q) and not re.search(r"grade|g3|mark|score|\bby\b", q):
                return Answer(f"I report final grades grouped by an attribute, not the average of **{gcol}** itself. "
                              f"Try *average final grade by {gcol}*.", calls)
            r = self._run(calls, "group_statistics", group_by=gcol, subject=subject)
            t = pd.DataFrame(r["table"])
            hi = t.sort_values("mean_G3", ascending=False).iloc[0]
            lo = t.sort_values("mean_G3").iloc[0]
            lines = [f"- {gcol} = **{row[gcol]}**: {int(row['students'])} records, mean G3 {row['mean_G3']:.2f}, "
                     f"pass rate {_pct(row['pass_rate'])}, High-risk {_pct(row['high_risk_rate'])}"
                     for row in t.to_dict(orient="records")]
            return Answer(
                f"Final grade by **{gcol}** ({r['description']}; subject: {r['subject_filter']}):\n\n" + "\n".join(lines)
                + f"\n\nHighest mean grade: {gcol} = **{hi[gcol]}** ({hi['mean_G3']:.2f}); lowest: {gcol} = **{lo[gcol]}** "
                  f"({lo['mean_G3']:.2f}). Differences are associations in this sample, not causes.", calls, t)

        return Answer(HELP_TEXT, calls)

    # ---------------- helpers
    @staticmethod
    def _group_col(cols: list[str], q: str) -> str | None:
        cands = [c for c in cols if c != "G3"]
        if not cands:
            return None
        m = re.search(r"\bby ([a-z' -]+)", q)
        if m:
            after = find_columns(m.group(1))
            after = [c for c in after if c != "G3"]
            if after:
                return after[0]
        return cands[0]

    @staticmethod
    def _parse_changes(q: str) -> dict:
        changes = {}
        for col, words in SYNONYMS.items():
            if col in ("cluster_name", "G3"):
                continue
            for w in sorted(words, key=len, reverse=True):
                m = re.search(r"(?<![a-z])" + re.escape(w) + r"(?:\s*(?:of|=|:|is|to|at)\s*|\s+)(\d+|yes|no)\b", q)
                if m:
                    v = m.group(1)
                    changes[col] = int(v) if v.isdigit() else v
                    break
        return changes

    @staticmethod
    def _parse_conditions(q: str) -> tuple[dict, list[str]]:
        """Return (filters, leftover words).

        Every recognised phrase is cut out of the question. Whatever is left and
        is not a neutral word was not understood, and the caller must not answer
        a count as if that word had never been there.
        """
        f: dict[str, str] = {}
        text = " " + q.replace("\u2019", "'") + " "

        def take(pattern: str, column: str | None = None, value: str | None = None) -> None:
            nonlocal text
            if column is not None and column in f:
                return
            m = re.search(pattern, text)
            if not m:
                return
            if column is not None:
                f[column] = value
            text = text[:m.start()] + " " + text[m.end():]

        # "pass rate" / "failure rate" name a statistic, they are not a condition.
        take(r"\b(?:pass|passing|fail|failing|failure) rates?\b")

        words = {"zero": "0", "no": "0", "one": "1", "two": "2", "three": "3"}
        operators = {"exactly": "", "equal to": "", "equals": "", "is": "", "of": "", "=": "", "==": "",
                     "aged": "", "age": "", "at least": ">=", "at most": "<=", "more than": ">", "over": ">",
                     "above": ">", "older than": ">", "less than": "<", "fewer than": "<", "under": "<",
                     "below": "<", "younger than": "<"}
        op = (r"(at least|at most|exactly|equal to|equals|is|of|more than|fewer than|less than|older than|"
              r"younger than|over|under|above|below|>=|<=|==|=|>|<)?")
        number = r"(zero|one|two|three|no|\d+)\b"
        numeric = [("failures", r"(?:(?:past|previous) )?(?:class )?failures?"),
                   ("absences", r"absences?"),
                   ("studytime", r"(?:study ?time)"),
                   ("age", r"(?:years? old|age)")]
        for column, noun in numeric:
            more = re.search(r"\b" + number + r" or more " + noun + r"\b", text)
            prefix = re.search(r"(?<![a-z])" + op + r"\s*\b" + number + r"\s+" + noun + r"\b", text)
            suffix = re.search(r"\b" + noun + r"\s*" + op + r"\s*" + number, text)
            match = more or prefix or suffix
            if match:
                if match is more:
                    sign, val = ">=", words.get(match.group(1), match.group(1))
                else:
                    sign, val = match.groups()
                    sign = operators.get(sign, sign or "")
                    val = words.get(val, val)
                if int(val) > C.SCHEMA[column]["max"]:
                    raise ValueError(f"{column} is coded from {C.SCHEMA[column]['min']} to {C.SCHEMA[column]['max']}.")
                f[column] = sign + val
                text = text[:match.start()] + " " + text[match.end():]
            elif column in ("failures", "absences") and re.search(
                    r"\b" + noun + r"\s*(?:=|is\b|>|<)|\b(?:exactly|\d+) (?:past |previous )?" + noun, text):
                raise ValueError(f"Please specify one whole number, for example {column} = 2.")
        for sign, words_ in ((">", "older than"), ("<", "younger than"), ("", "aged")):
            m = re.search(r"\b" + words_ + r" (\d+)\b", text)
            if m and "age" not in f:
                f["age"] = sign + m.group(1)
                text = text[:m.start()] + " " + text[m.end():]

        neg = r"(?:don't|do not|doesn't|does not|didn't|did not|haven't|have not|aren't|are not|isn't|is not|not|without|no|never)"
        has = r"(?:with|have|has|had|having|get|gets|receive|receives|take|takes|attend|attends|do|does|join)"
        past = r"(?:past |previous )?(?:class )?failures?"
        take(r"\b(?:no|without|zero) " + past + r"\b", "failures", "0")
        take(r"\b(?:never|not|haven't) failed (?:a |any )?class(?:es)?(?: before)?\b", "failures", "0")
        take(r"\b(?:with|have|had|at least one|any) " + past + r"\b", "failures", ">=1")

        for level in ("High", "Medium", "Low"):
            word = level.lower()
            take(r"\b(?:not|non|aren't|isn't)[- ](?:at |a |in )?" + word + r"[- ]risk\b", "risk_level", "!=" + level)
            take(r"\b" + word + r"[- ]risk\b", "risk_level", level)

        higher = r"(?:higher(?: education)?|university|college)(?: plans)?"
        verb = r"(?:(?:want|wants|wanting|plan|plans|planning) )?(?:(?:to (?:take|pursue|go to|attend)|on) )?(?:a )?"
        take(r"\b" + neg + r" " + verb + higher + r"\b", "higher", "no")
        take(r"\b(?:want|wants|wanting|plan|plans|planning) (?:(?:to (?:take|pursue|go to|attend)|on) )?" + higher + r"\b",
             "higher", "yes")
        take(r"\bwith higher(?: education)? plans\b", "higher", "yes")

        yes_no = [("internet", r"(?:home )?internet(?: access)?(?: at home)?"),
                  ("schoolsup", r"(?:extra )?(?:school|educational) support"),
                  ("famsup", r"(?:family|parental) (?:educational )?support"),
                  ("paid", r"(?:extra )?(?:paid (?:extra )?classes|tutoring|private lessons)"),
                  ("activities", r"(?:(?:extra[- ]?curricular) )?activities")]
        for column, noun in yes_no:
            take(r"\b" + neg + r" (?:" + has + r" )?(?:an? |any )?" + noun + r"\b", column, "no")
            take(r"\b" + has + r" (?:an? )?" + noun + r"\b", column, "yes")
        take(r"\b" + neg + r" (?:attend(?:ed)? )?nursery(?: school)?\b", "nursery", "no")
        take(r"\b(?:attend(?:ed)?|went to) nursery(?: school)?\b", "nursery", "yes")
        take(r"\b(?:not|aren't|are not|isn't|without) (?:in )?(?:a )?(?:romantic )?(?:relationship|dating)\b", "romantic", "no")
        take(r"\bsingle\b", "romantic", "no")
        take(r"\bromantic(?= (?:students|pupils|records))", "romantic", "yes")
        take(r"\b(?:in a (?:romantic )?relationship|dating|with a (?:boyfriend|girlfriend))\b", "romantic", "yes")

        fail_obj = r"(?: (?:the )?(?:year|course|class|exam))?"
        take(r"\b(?:did not|didn't|do not|don't|not|never) fail(?:ed|ing)?" + fail_obj + r"\b", "passed", "1")
        take(r"\b(?:did not|didn't|do not|don't|not|never) pass(?:ed|ing)?" + fail_obj + r"\b", "passed", "0")
        take(r"\bfail(?:ed|ing|s)?" + fail_obj + r"\b", "passed", "0")
        take(r"\bpass(?:ed|ing|es)?" + fail_obj + r"\b", "passed", "1")

        take(r"\b(?:female|females|girl|girls|women)\b", "sex", "F")
        take(r"\b(?:male|males|boy|boys|men)\b", "sex", "M")
        take(r"\b(?:gp|gabriel pereira)\b", "school", "GP")
        take(r"\b(?:ms|mousinho(?: da silveira)?)\b", "school", "MS")
        take(r"\burban(?: areas?)?\b", "address", "U")
        take(r"\brural(?: areas?)?\b", "address", "R")
        take(r"\bmath(?:s|ematics)?\b", "subject", "Math")
        take(r"\bportuguese\b", "subject", "Portuguese")

        neutral = set(
            "how many much number numbers count total students student pupils pupil learners records record people "
            "are is was were be been am do does did have has had having with who whom that which whose and a an the "
            "in at on for from to of their them they there what what's whats percentage percent proportion share "
            "fraction rate average mean median grade grades g3 final mark marks score scores risk school schools "
            "course courses class classes dataset data set overall altogether all both get gets got receive here "
            "this these those its it's it project tell show give me us can could you please i we our overview "
            "summary summarise summarize describe size rows about currently year also live lives living home "
            "high low medium pass passing fail failing levels level".split())
        if "risk_level" in f or "passed" in f:
            neutral -= {"high", "low", "medium", "pass", "passing", "fail", "failing"}
        leftover = [w for w in re.findall(r"[a-z0-9_']+", text) if w not in neutral]
        return f, leftover

    @staticmethod
    def _refuse(words: list[str], calls: list) -> Answer:
        shown = " ".join(words)
        return Answer(
            f"I could not turn **\"{shown}\"** into a condition I can check on this data, so I will not guess a number.\n\n"
            "I can filter by sex, school, subject, urban/rural, risk level, pass/fail, past failures, absences, "
            "age, study time, internet, school or family support, paid classes, activities, nursery, relationship "
            "and higher-education plans. For example: *How many female students are high risk?*", calls)

    def _filter_answer(self, calls, filters: dict) -> Answer:
        outcome = {k: v for k, v in filters.items() if k in ("risk_level", "passed")}
        group = {k: v for k, v in filters.items() if k not in outcome}

        def label() -> str:
            parts = []
            if "risk_level" in outcome:
                v = outcome["risk_level"]
                parts.append(f"not {v[2:]} risk" if v.startswith("!=") else f"{v} risk")
            if "passed" in outcome:
                parts.append("passing" if outcome["passed"] == "1" else "failing (G3 below 10)")
            return " and ".join(parts)

        def describe(applied: dict) -> str:
            return ", ".join(f"{k} {v}" for k, v in applied.items())

        if outcome and group:
            g = self._run(calls, "filter_students", conditions=group)
            r = self._run(calls, "filter_students", conditions=filters)
            if g["students"] == 0:
                return Answer(f"No records match ({describe(g['conditions'])}).", calls)
            tail = ""
            if outcome == {"risk_level": "High"}:
                tail = f", compared with {_pct(g['overall_high_risk_rate'])} High risk overall"
            return Answer(
                f"**{g['students']} records** match ({describe(g['conditions'])}); **{r['students']}** of them are "
                f"**{label()}** ({_pct(r['students'] / g['students'])}){tail}. "
                f"The group's mean G3 is {g['mean_G3']} (overall {g['overall_mean_G3']}).", calls)
        r = self._run(calls, "filter_students", conditions=filters)
        if r["students"] == 0:
            return Answer(f"No records match ({describe(r['conditions'])}).", calls)
        if outcome:
            total = len(self.tb.df)
            return Answer(
                f"**{r['students']} of {total} records** ({_pct(r['students'] / total)}) are **{label()}**. "
                f"Their mean G3 is {r['mean_G3']} (overall {r['overall_mean_G3']}).", calls)
        return Answer(
            f"**{r['students']} records** match ({describe(r['conditions'])}), {_pct(r['share_of_dataset'])} of the data. "
            f"Their mean G3 is **{r['mean_G3']}** (overall {r['overall_mean_G3']}), pass rate {_pct(r['pass_rate'])}, "
            f"High-risk rate **{_pct(r['high_risk_rate'])}** (overall {_pct(r['overall_high_risk_rate'])}).", calls)


HELP_TEXT = """I answer questions using only this project's data, models and clusters. Try for example:

- *How many students are in the dataset and how many are high risk?*
- *What is the average final grade by study time?* (or by sex, school, higher, internet, Mjob, cluster ...)
- *Which model performed best?* / *How accurate is the mid-year model?*
- *What are the most important factors for risk?*
- *Describe the student clusters.*
- *What is the correlation between absences and final grade?*
- *How many students with past failures are high risk?*
- *What would the model predict for a student with studytime 4 and absences 2?*
- *How are the risk categories defined?*

If a question needs information the project does not contain, I will say so rather than guess."""


# ---------------------------------------------------------------------------
# Claude engine (optional)
# ---------------------------------------------------------------------------
CLAUDE_MODEL = os.getenv("ASSISTANT_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = f"""You are the Smart Data Mining Assistant inside a student academic-risk web app
(AIE323 Data Mining project, UCI Student Performance dataset: 1,044 records of Portuguese secondary
students in Math and Portuguese, final grade G3 on 0-20).

Answer only from tool results. Every number you state must come from a tool result in this
conversation; if no tool can answer, say that the project data does not contain the answer.
Call tools before answering any factual question, and call several when a question needs it.
Keep answers short (under 180 words), lead with the direct answer, cite the key numbers, and
name the tool evidence you used in one closing line ("Evidence: ...").
Say when a result is an association rather than a cause. Risk estimates are not definitive
judgments about individual students.
Risk levels: High = G3 0-9 (fail), Medium = 10-13, Low = 14-20.
Modes: 'early' model uses no prior grades; 'midyear' also uses G1 and G2.
Valid column names: {", ".join(GROUPABLE + ["G3", "passed", "risk_level"])}."""


class ClaudeEngine:
    name = f"Claude ({CLAUDE_MODEL}) with project tools"

    def __init__(self, toolbox: Toolbox, client=None, max_tool_rounds: int = 6):
        self.tb = toolbox
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.max_tool_rounds = max_tool_rounds

    def answer(self, question: str, history: list[dict] | None = None) -> Answer:
        import anthropic

        messages = list(history or []) + [{"role": "user", "content": question}]
        calls: list[dict] = []
        try:
            for _ in range(self.max_tool_rounds):
                resp = self.client.beta.messages.create(
                    model=CLAUDE_MODEL,
                    max_tokens=16000,
                    system=SYSTEM_PROMPT,
                    tools=TOOL_SCHEMAS,
                    messages=messages,
                    thinking={"type": "adaptive"},
                    output_config={"effort": "medium"},
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                )
                if resp.stop_reason == "refusal":
                    return Answer("The model declined to answer this question.", calls, engine="claude")
                if resp.stop_reason == "pause_turn":
                    messages.append({"role": "assistant", "content": resp.content})
                    continue
                if resp.stop_reason != "tool_use":
                    text = "".join(b.text for b in resp.content if b.type == "text").strip()
                    if resp.stop_reason == "max_tokens":
                        text += "\n\n_(answer truncated)_"
                    return Answer(text or "(no answer)", calls, engine="claude")
                messages.append({"role": "assistant", "content": resp.content})
                results = []
                for block in resp.content:
                    if block.type != "tool_use":
                        continue
                    try:
                        out = self.tb.call(block.name, dict(block.input or {}))
                        calls.append({"tool": block.name, "args": dict(block.input or {}), "result": out})
                        results.append({"type": "tool_result", "tool_use_id": block.id,
                                        "content": json.dumps(out, default=_json_default)})
                    except Exception as e:  # tool errors go back to the model, never crash the app
                        results.append({"type": "tool_result", "tool_use_id": block.id,
                                        "content": f"Error: {e}", "is_error": True})
                messages.append({"role": "user", "content": results})
            return Answer("I could not finish the analysis within the tool-call limit.", calls, engine="claude")
        except anthropic.AuthenticationError:
            raise RuntimeError("The Anthropic API key is invalid.")
        except anthropic.RateLimitError:
            raise RuntimeError("The AI service is rate limited. Try again shortly.")
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"AI service error ({e.status_code}).")
        except anthropic.APIConnectionError:
            raise RuntimeError("Could not reach the AI service.")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def claude_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


class Assistant:
    """Uses Claude when credentials exist; otherwise (or on any API failure) the grounded engine."""

    def __init__(self, svc: ProjectService, use_claude: bool | None = None, client=None):
        self.toolbox = Toolbox(svc)
        self.grounded = GroundedEngine(self.toolbox)
        want = claude_available() if use_claude is None else use_claude
        self.claude = ClaudeEngine(self.toolbox, client=client) if want else None

    def ask(self, question: str) -> Answer:
        if not question or not question.strip():
            return Answer("Please type a question.")
        if len(question) > 1000:
            return Answer("Please keep questions under 1,000 characters.")
        if self.claude is not None:
            try:
                return self.claude.answer(question)
            except RuntimeError as e:
                a = self.grounded.answer(question)
                a.text = f"_(AI service unavailable: {e} Answered by the grounded engine.)_\n\n" + a.text
                return a
        return self.grounded.answer(question)
