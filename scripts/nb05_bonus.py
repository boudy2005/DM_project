from nb_helpers import SETUP, code, md

CELLS = [
md("""
# 05 · Bonus: Smart Data Mining Assistant & What-If Analysis - verification
This notebook runs the **same code the web app uses** (`studentrisk/assistant.py`, `studentrisk/service.py`) and
checks it against independent ground truth.
"""),
code(SETUP + """
from studentrisk.service import ProjectService
from studentrisk.assistant import Assistant, TOOL_SCHEMAS
from studentrisk.assistant_checks import run_checks
svc = ProjectService()
assistant = Assistant(svc, use_claude=False)   # deterministic grounded engine (no API key needed)
print("engine:", assistant.grounded.name)
print("tools:", [t["name"] for t in TOOL_SCHEMAS])
"""),
md("""
## Part A - Smart Data Mining Assistant (Task 1)

**Design.**
* **Grounded tools** (`Toolbox`): dataset overview, group statistics, correlation, model performance, feature importance,
  cluster summary, filtered statistics, scenario prediction with the real model, and risk-threshold definitions. Each tool
  computes its answer from the processed data, `metrics.json`, the cluster profiles or the saved models **at question
  time**.
* **Two interchangeable engines** use the same tools:
  * *Grounded engine* (default, no API key): a deterministic intent router maps the question to tools and fills the
    answer from the tool results.
  * *Claude engine* (when `ANTHROPIC_API_KEY` is set): Claude (`claude-opus-5-5`) chooses which tools to call through
    the Anthropic tool-use API. The system prompt forbids stating any number that does not come from a tool result.
    If the API fails, the app falls back to the grounded engine.
* **Scope:** the default router supports specific question patterns. Inspect the filters in Evidence, and every answer lists the
  tool calls and raw results used ("Evidence" in the app).
"""),
md("### A.1 Three (+) demonstration questions with their answers"),
code("""
for q in ["How many students are in the dataset and how many are high risk?",
          "How many students with past failures are high risk?",
          "How many students with exactly two past failures are high risk?",
          "Which model performed best?",
          "Describe the student clusters",
          "What would the model predict for a student with failures 2 and higher no?"]:
    a = assistant.ask(q)
    print("Q:", q); print("Tools:", [(c["tool"], c["args"]) for c in a.tool_calls]); print(a.text.replace("**", "")); print("-" * 100)
"""),
md("""
### A.2 Verification against independently computed ground truth
`run_checks` recomputes each expected value **directly from the raw CSV files and saved artifacts** (not through the
assistant's tools) and checks that the value appears in the assistant's answer.
"""),
code("""
checks = run_checks(assistant)
assert checks.found_in_answer.all()
print(f"verified {checks.found_in_answer.sum()} / {len(checks)} facts across {checks.question.nunique()} questions")
checks[["question", "fact", "expected", "found_in_answer", "ground_truth_source"]]
"""),
code("""
# Manual cross-check of three answers with plain pandas, written out in full
raw = pd.concat([pd.read_csv(C.DATA_RAW / "student-mat.csv", sep=";"), pd.read_csv(C.DATA_RAW / "student-por.csv", sep=";")])
print("Q1 records:", len(raw), "| High risk (G3<10):", int((raw.G3 < 10).sum()))
print("Q2 failures>=1:", int((raw.failures >= 1).sum()), "| of them G3<10:", int(((raw.failures >= 1) & (raw.G3 < 10)).sum()))
print("Exactly two failures, High risk:", int(((raw.failures == 2) & (raw.G3 < 10)).sum()))
print("Q3 mean G3 by studytime:", raw.groupby("studytime").G3.mean().round(2).to_dict())
"""),
md("""
**Result.** Every number checked in the assistant's answers equals the value recomputed with plain pandas from the
original files or read from the training artifacts. The same check runs in the app (*AI assistant -> Verify answers*)
and in the test-suite (`tests/test_bonus.py`), so a regression would be caught.
"""),
code("""
a = assistant.ask("What will the weather be in Cairo tomorrow?")
print("tool calls:", a.tool_calls); print(a.text[:200])
"""),
md("Out-of-scope questions trigger **no tool call and no invented answer**."),
md("""
## Part B - What-If Analysis (Task 2)
The simulator (`ProjectService.what_if`, `sweep`, `population_what_if`) runs the **deployed classifier, regressor and
clusterer** on the original and modified inputs. In the app the user changes inputs with sliders and dropdowns and sees
side-by-side probability bars, grade deltas, sensitivity curves, group-level shifts and a decision-threshold trade-off.

> **Model predictions do not establish causation.** A what-if shows how the model's estimate responds when one input
> changes and the others are held fixed. It is not evidence that changing that behaviour would change the grade.
"""),
code("""
SCEN = {
 "A. Study habits change after past failures": ("early", {"studytime": 1, "failures": 2, "absences": 16, "higher": "no", "goout": 5, "Walc": 4, "Dalc": 2},
                                              {"studytime": 3, "absences": 2, "higher": "yes"}),
 "B. Cutting absences only": ("early", {"absences": 30}, {"absences": 0}),
 "C. Adding school support": ("early", {"failures": 1, "studytime": 1}, {"schoolsup": "yes", "paid": "yes", "studytime": 2}),
 "D. Weekend social life": ("early", {}, {"goout": 5, "Walc": 5, "Dalc": 3}),
 "E. Mid-year: G2 drops 12 -> 7": ("midyear", {"G1": 12, "G2": 12}, {"G2": 7}),
}
rows = []
for name, (mode, over, ch) in SCEN.items():
    base = {**svc.typical_student(mode), **over}
    r = svc.what_if(base, ch, mode)
    o, m = r["original"], r["modified"]
    rows.append({"scenario": name, "mode": mode, "orig_risk": o["risk_level"], "orig_P(High)": o["p_High"], "orig_G3": o["predicted_G3"],
                 "new_risk": m["risk_level"], "new_P(High)": m["p_High"], "new_G3": m["predicted_G3"],
                 "orig_group": o["cluster_name"], "new_group": m["cluster_name"]})
wi = pd.DataFrame(rows); wi.round(3)
"""),
code("""
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
x = np.arange(len(wi)); w = .38
ax[0].bar(x - w/2, wi["orig_P(High)"], w, label="original", color="#9aa5b1"); ax[0].bar(x + w/2, wi["new_P(High)"], w, label="modified", color="#2b59c3")
ax[0].set_xticks(x, [s[:1] for s in wi.scenario]); ax[0].set_title("P(High risk): original vs modified"); ax[0].legend()
ax[1].bar(x - w/2, wi.orig_G3, w, color="#9aa5b1"); ax[1].bar(x + w/2, wi.new_G3, w, color="#2b59c3")
ax[1].set_xticks(x, [s[:1] for s in wi.scenario]); ax[1].set_title("Predicted G3: original vs modified"); ax[1].axhline(9.5, ls="--", c="k")
save(fig, "fig29_whatif_scenarios"); plt.show()
"""),
code("""
base = svc.typical_student("early")
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for a, f in zip(ax, ["failures", "absences", "Walc"]):
    sw = svc.sweep(base, f, "early")
    for lab in C.RISK_LABELS: a.plot(sw[f], sw[f"p_{lab}"], marker=".", color=C.RISK_COLORS[lab], label=lab)
    a.set_title(f"Sensitivity: {f} (typical student, early model)"); a.set_ylim(0, 1); a.legend()
save(fig, "fig30_whatif_sensitivity"); plt.show()
"""),
code("""
pop = []
for label, mask, fn in [
    ("studytime +1 for studytime=1", svc.data.studytime == 1, lambda X: X.assign(studytime=np.minimum(X.studytime + 1, 4))),
    ("absences halved for >10 absences", svc.data.absences > 10, lambda X: X.assign(absences=X.absences // 2)),
    ("higher=yes for students with failures", svc.data.failures > 0, lambda X: X.assign(higher="yes"))]:
    r = svc.population_what_if(fn, "early", subset=svc.data[mask])
    pop.append({"intervention": label, "n": r["n"], "High before": r["before"]["High"], "High after": r["after"]["High"],
                "mean P(High) before": r["mean_p_high_before"], "after": r["mean_p_high_after"]})
pd.DataFrame(pop).round(3)
"""),
md("""
### Interpretation of the scenarios (numbers from the table above)
* **A - Study habits change after past failures:** the profile (two failures, 16 absences, no university plans, heavy
  socialising) is High risk with P(High) ≈ 0.61. Raising study time, cutting absences and adding higher-education plans
  lowers P(High) only to ≈ 0.54 and raises the predicted grade by ≈ 0.3. The class stays **High**. The early model
  attributes most of this student's risk to the **two past failures, which a behaviour change cannot undo**. The
  student also moves from the *No higher-ed plans* to the *Higher social and alcohol use* group because the higher-education answer
  changed while the going-out and alcohol answers did not.
* **B - Cutting absences only (30 -> 0):** the risk class and P(High) stay practically unchanged (≈0.08). The
  regressor's predicted grade rises ≈0.7 points. Absences are only weakly related to G3 (Spearman ≈ −0.11) and
  zero absences also occur among zero-grade records, so the models give attendance little weight on its own.
* **C - Adding school support (+ paid classes, more study):** P(High) is essentially unchanged (0.394 -> 0.391), and
  the clusterer moves the student into the *Receiving school support* group. In the training data supported students
  were weaker (selection effect, NB01 Fig 11), so "support = yes" carries a risk signal that cancels the benefit of more
  study. This is the causation trap the disclaimer warns about: it is **not** evidence that support does not help.
* **D - Weekend social life:** heavy going-out and drinking lowers the predicted grade by ≈1.1 points and slightly raises
  P(High) (0.073 -> 0.088). The student moves into the *Higher social and alcohol use* group, so the clusterer reacts more
  strongly than the risk classifier.
* **E - Mid-year grade drop:** with G1 = G2 = 12 the student is Medium risk with P(High) ≈ 0; a G2 drop to 7 makes
  the mid-year model predict **High risk** (P ≈ 0.55) and a failing grade (7.7). Period grades dominate the mid-year
  model.
* **Population level:** applying a change to a whole group shifts the predicted risk mix only a little (e.g. halving
  absences for the 115 students with more than 10 moves 7 of them out of High risk). The early models mainly
  respond to fixed history (failures) and background, which is a useful planning insight. A real effect would need a
  controlled pilot.

**Overall:** the simulator runs the real models and shows that predicted risk is driven more by history (failures,
prior grades) than by single habits. That is consistent with the feature importance and a reminder that these are
associations, not causes.
"""),
]
