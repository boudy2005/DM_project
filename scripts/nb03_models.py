from nb_helpers import SETUP, code, md

CELLS = [
md("""
# 03 · Classification & Regression: Algorithms, Tuning, Evaluation, Interpretation
* **Classification** of risk level (High / Medium / Low): baseline + 6 algorithms, grouped-CV comparison, grid-search
  tuning, held-out test evaluation, error analysis, feature importance and local explanations.
* **Regression** of the final grade G3: baseline + 3 algorithms.
* Both are run in two scenarios: **early warning** (no grades) and **mid-year** (with G1, G2).

All functions come from `studentrisk/modeling.py`; `python -m studentrisk.train` runs exactly the same code to
produce the deployed models (checked at the end of this notebook).
"""),
code(SETUP + """
import json, joblib
from studentrisk import modeling as M
from studentrisk.train import select_best
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve, auc
df = load_combined()
train, test = split_train_test(df)
print(len(train), len(test))
"""),
md("""
## 1. Algorithm choice and justification
| Model | Family | Why it is a candidate |
|---|---|---|
| **Dummy (most frequent)** | baseline | the minimum any model must beat; it shows the cost of imbalance (≈50% accuracy, 0 High-risk recall) |
| Logistic Regression | linear | interpretable, strong on small data; class-weighted |
| Decision Tree | tree | fully interpretable rules; captures interactions such as failures × higher |
| Random Forest | bagging ensemble | robust to noise and outliers, handles non-linear effects (absences U-shape) |
| Gradient Boosting (HistGB) | boosting ensemble | usually the strongest on tabular data |
| SVM (RBF) | kernel | flexible decision boundary on scaled data |
| k-NN | instance-based | similarity-based, the same idea as "students like this one" |

Imbalance is handled with `class_weight="balanced"` (no synthetic oversampling, because SMOTE on ordinal Likert data
creates unrealistic fractional answers). Metrics: **macro-F1** (primary), balanced accuracy, **High-risk recall**
(missing a failing student is the costliest error), ROC-AUC.
"""),
md("## 2. Early-warning classification - grouped 5-fold CV comparison (default hyper-parameters)"),
code("""
cv_early = M.compare_classifiers(train, "early")
cv_early.round(3)
"""),
code("""
def plot_cv(cv, title, name):
    fig, ax = plt.subplots(figsize=(10, 4))
    d = cv.sort_values("macro_f1")
    ax.barh(d.model, d.macro_f1, xerr=d.macro_f1_std, color="#2b59c3", alpha=.8, label="macro-F1")
    ax.scatter(d.high_risk_recall, d.model, color="#d1495b", zorder=3, label="High-risk recall")
    ax.set_xlim(0, 1); ax.legend(loc="lower right"); ax.set_title(title)
    save(fig, name); plt.show()
plot_cv(cv_early, "Early warning: grouped 5-fold CV", "fig18_cv_early")
"""),
md("""
**Interpretation.** All real models clearly beat the baseline (macro-F1 0.22). The ensembles, SVM and logistic regression
cluster at **0.55-0.57**, differences that are within one fold standard deviation (≈0.02-0.04). The single decision
tree and k-NN are weaker: the tree overfits, and k-NN suffers from many weakly informative dimensions. Logistic
regression has the best High-risk recall at default settings. Predicting the final grade **without any grades** is
inherently hard: the questionnaire captures background and habits, not the year's events (dropping out, illness).
"""),
md("## 3. Hyper-parameter tuning (GridSearchCV, grouped stratified 5-fold, refit on macro-F1)"),
code("""
tuned = {}
rows = []
for name, grid in M.CLS_GRIDS.items():
    s = M.tune(train, "early", name, "cls")
    tuned[name] = s
    i = s.best_index_
    rows.append({"model": name, "n_configs": len(s.cv_results_["params"]),
                 "best_params": {k.replace("model__", ""): v for k, v in s.best_params_.items()},
                 "cv_macro_f1": s.cv_results_["mean_test_macro_f1"][i], "cv_macro_f1_std": s.cv_results_["std_test_macro_f1"][i],
                 "cv_high_risk_recall": s.cv_results_["mean_test_high_recall"][i]})
tuned_early = pd.DataFrame(rows)
tuned_early.round(3)
"""),
code("""
best_name = select_best(tuned_early.to_dict("records"))
print("Selected (CV only):", best_name)
best_early = tuned[best_name].best_estimator_
"""),
md("""
**Selection rule.** Models within **0.01 macro-F1** of the best CV score are treated as tied (0.01 is about half of
the fold-to-fold std, so smaller gaps are noise). Among tied models we choose the highest **CV High-risk recall**. The
test set plays no part in the choice.
"""),
md("## 4. Held-out test evaluation (early warning)"),
code("""
rows = []
for name, s in tuned.items():
    r = M.evaluate_classifier(s.best_estimator_, test, "early"); r["model"] = name; rows.append(r)
from sklearn.dummy import DummyClassifier
Xtr, ytr, _ = M.xy(train, "early", "cls")
base = M.make_pipeline(DummyClassifier(strategy="most_frequent"), "early").fit(Xtr, ytr)
r = M.evaluate_classifier(base, test, "early"); r["model"] = "Baseline"; rows.append(r)
test_early = pd.DataFrame(rows).set_index("model")[["accuracy", "balanced_accuracy", "macro_f1", "high_risk_recall", "high_risk_precision", "roc_auc_ovr"]]
test_early.round(3)
"""),
code("""
Xte, yte, _ = M.xy(test, "early", "cls")
pred = best_early.predict(Xte)
print(classification_report(yte, pred, target_names=C.RISK_LABELS, digits=3))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=C.RISK_LABELS).plot(ax=ax[0], colorbar=False)
ConfusionMatrixDisplay(confusion_matrix(yte, pred, normalize="true"), display_labels=C.RISK_LABELS).plot(ax=ax[1], colorbar=False, values_format=".0%")
ax[0].set_title(f"{best_name} (early) - counts"); ax[1].set_title("normalised by true class")
save(fig, "fig19_confusion_early"); plt.show()
"""),
md("""
**Interpretation.** On held-out proxy keys the early-warning model reaches macro-F1 ≈ 0.53 and ROC-AUC ≈ 0.72, against
0.22 / 0.50 for the baseline. About half of the truly failing students are flagged as High risk, and almost all
mistakes are **between neighbouring classes** (High↔Medium, Medium↔Low). High and Low are rarely confused, so
the model ranks students sensibly even when it misses the exact class. The test score is a few points below the CV
score, which is normal variance for 209 test records.
"""),
md("### 4.1 Threshold analysis - trading precision for recall"),
code("""
p_high = best_early.predict_proba(Xte)[:, list(best_early.classes_).index(0)]
y_high = (yte == 0).astype(int)
prec, rec, thr = precision_recall_curve(y_high, p_high)
predictions_early = pd.DataFrame({"risk_level": test["risk_level"].to_numpy(), "p_High": p_high})
ap, share = M.high_risk_average_precision(predictions_early)
print(f"Average precision (PR-AUC) for High risk: {ap:.3f}   random ranking: {share:.3f}")
fpr, tpr, _ = roc_curve(y_high, p_high)
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title(f"ROC High vs rest (AUC {auc(fpr, tpr):.3f})"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("recall")
ax[1].plot(rec, prec); ax[1].axhline(y_high.mean(), ls="--", c="k"); ax[1].set_title(f"PR High vs rest (AP {M.high_risk_average_precision(predictions_early)[0]:.3f})"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
ths = np.arange(0.1, 0.8, 0.05)
tab = pd.DataFrame([{"threshold": t, "recall": ((p_high >= t) & (y_high == 1)).sum() / y_high.sum(),
                     "precision": ((p_high >= t) & (y_high == 1)).sum() / max((p_high >= t).sum(), 1),
                     "flagged": int((p_high >= t).sum())} for t in ths])
ax[2].plot(tab.threshold, tab.recall, marker="o", label="recall"); ax[2].plot(tab.threshold, tab.precision, marker="o", label="precision")
ax[2].legend(); ax[2].set_title("High-risk flag vs threshold")
save(fig, "fig20_threshold_early"); plt.show()
tab.round(3)
"""),
md("""
**Interpretation.** The default rule (most probable class) catches 54% of failing students. Flagging at
**P(High) ≥ 0.30** raises recall to **65%** (precision 0.42, 72 of 209 students flagged), and at 0.20 recall reaches
87% (precision 0.36). A school that wants to miss fewer failing students can choose a lower threshold, accepting more
supportive check-ins with students who would have passed. The deployed app exposes this trade-off in the what-if
simulator (*Decision threshold* tab). PR-AUC is well above the 0.22 prevalence line.
"""),
md("### 4.2 Error analysis"),
code("""
res = test[["student_id", "subject", "G3", "risk_level", "failures", "absences", "higher", "studytime", "schoolsup", "G1", "G2"]].copy()
res["pred"] = [C.RISK_LABELS[i] for i in pred]; res["p_High"] = p_high
missed = res[(res.risk_level == "High") & (res.pred != "High")]
false_alarm = res[(res.risk_level != "High") & (res.pred == "High")]
print(f"missed High risk: {len(missed)} / {(res.risk_level == 'High').sum()}  |  false alarms: {len(false_alarm)}")
print(f"missed with G3 = 0 (zero grades): {(missed.G3 == 0).mean():.0%}   missed with no past failures: {(missed.failures == 0).mean():.0%}   missed wanting higher ed.: {(missed.higher == 'yes').mean():.0%}")
print(f"caught High: failures>0 share = {(res[(res.risk_level=='High') & (res.pred=='High')].failures > 0).mean():.0%}")
print("error rate by subject:", res.assign(err=res.pred != res.risk_level).groupby("subject").err.mean().round(3).to_dict())
missed.sort_values("G3").head(12)
"""),
md("""
**Interpretation (errors).** 21 of the 46 failing test students are missed and there are 29 false alarms.
* **Prior failures alone miss many cases.** 95% of them have *no* past failure and 90% want
  higher education. Most failed narrowly (G3 7-9), and only 3 (14%) are zero-grade records. The data cannot identify why these students failed.
* **Caught** High-risk students are dominated by those with past failures (80%), so the model leans on the strongest
  historical signal.
* **False alarms** are mostly students with risk markers (failures, school support, no higher-education plans) who
  then passed. Every false alarm consumes review time, which a school would need to budget for.
* **Math is harder to predict** (error rate 53% vs 43% for Portuguese), in line with its wider grade spread.
* This is the main limitation of early prediction, and the reason the mid-year model exists.
"""),
md("### 4.3 Global feature importance (permutation importance on the test set)"),
code("""
from studentrisk.explain import global_importance
imp_early = global_importance(best_early, Xte, yte, scoring="f1_macro")
fig, ax = plt.subplots(figsize=(9, 5))
d = imp_early.head(15).iloc[::-1]
ax.barh(d.feature, d.importance, xerr=d["std"], color="#2b59c3"); ax.set_title(f"Permutation importance - {best_name} (early)")
ax.set_xlabel("drop in macro-F1 when the feature is shuffled")
save(fig, "fig21_importance_early"); plt.show()
imp_early.head(10).round(4)
"""),
md("""
**Interpretation.** **failures** is by far the most important input, followed by school, sex, mother's education,
school support and higher-education plans, consistent with the EDA. Importances are small in absolute terms because
no single attribute is decisive and correlated attributes share credit (shuffling Medu barely hurts when Fedu and
`parent_edu_max` remain). `schoolsup` is a *marker* of students already identified as struggling, not a harmful
treatment.
"""),
md("### 4.4 Local explanation for one student"),
code("""
from studentrisk.explain import local_explanation, reference_profile, explanation_sentence
ref = reference_profile(train, C.FEATURES_EARLY)
i = int(np.argmax(p_high))  # the test student with the highest predicted risk
row = test.iloc[[i]][C.FEATURES_EARLY]
e = local_explanation(best_early, row, ref)
print(f"true G3 = {test.iloc[i].G3}, P(High) = {p_high[i]:.2f}")
print(explanation_sentence(e).replace("**", ""))
e.head(8)
"""),
md("""
The local explanation resets each input of this student to a typical value and measures how P(High) changes. The
same method runs in the deployed app for every prediction.
"""),
md("## 5. Mid-year scenario (G1 and G2 available)"),
code("""
cv_mid = M.compare_classifiers(train, "midyear")
plot_cv(cv_mid, "Mid-year: grouped 5-fold CV", "fig22_cv_midyear")
tuned_mid = {n: M.tune(train, "midyear", n, "cls") for n in M.CLS_GRIDS}
rows = [{"model": n, "cv_macro_f1": s.cv_results_["mean_test_macro_f1"][s.best_index_],
         "cv_high_risk_recall": s.cv_results_["mean_test_high_recall"][s.best_index_],
         **{f"test_{k}": v for k, v in M.evaluate_classifier(s.best_estimator_, test, "midyear").items()
            if k in ("macro_f1", "high_risk_recall", "roc_auc_ovr", "accuracy")}} for n, s in tuned_mid.items()]
mid_tab = pd.DataFrame(rows); best_mid_name = select_best(mid_tab.to_dict("records"))
print("Selected:", best_mid_name); mid_tab.round(3)
"""),
code("""
best_mid = tuned_mid[best_mid_name].best_estimator_
Xm, ym, _ = M.xy(test, "midyear", "cls")
pm = best_mid.predict(Xm)
print(classification_report(ym, pm, target_names=C.RISK_LABELS, digits=3))
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(ym, pm, normalize="true"), display_labels=C.RISK_LABELS).plot(ax=ax, colorbar=False, values_format=".0%")
ax.set_title(f"{best_mid_name} (mid-year)"); save(fig, "fig23_confusion_midyear"); plt.show()
imp_mid = global_importance(best_mid, Xm, ym, scoring="f1_macro"); imp_mid.head(6).round(4)
"""),
md("""
**Interpretation.** With period grades, macro-F1 jumps to ≈0.84 and High-risk recall to ≈0.87; G2 dominates the
importance ranking, followed by G1. Almost all remaining errors are between neighbouring classes, i.e. grades near the
9/10 and 13/14 boundaries. **The absence count lacks a cutoff date. A true day-one deployment needs a separate evaluation. Switch to the mid-year model only after both G1 and G2 are available.**
"""),
md("## 6. Regression of the final grade G3"),
code("""
reg_rows = []
for mode in ["early", "midyear"]:
    cvr = M.compare_regressors(train, mode); cvr["mode"] = mode; reg_rows.append(cvr)
pd.concat(reg_rows).round(3)
"""),
code("""
reg_best = {}
rows = []
for mode in ["early", "midyear"]:
    searches = {n: M.tune(train, mode, n, "reg") for n in M.REG_GRIDS}
    best_r = min(searches, key=lambda n: -searches[n].cv_results_["mean_test_rmse"][searches[n].best_index_])
    reg_best[mode] = searches[best_r].best_estimator_
    for n, s in searches.items():
        rows.append({"mode": mode, "model": n, "cv_rmse": -s.cv_results_["mean_test_rmse"][s.best_index_],
                     **M.evaluate_regressor(s.best_estimator_, test, mode)})
from sklearn.dummy import DummyRegressor
for mode in ["early", "midyear"]:
    Xr, yr, _ = M.xy(train, mode, "reg")
    rows.append({"mode": mode, "model": "Baseline (mean)", **M.evaluate_regressor(M.make_pipeline(DummyRegressor(), mode).fit(Xr, yr), test, mode)})
reg_tab = pd.DataFrame(rows); reg_tab.round(3)
"""),
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, mode in zip(ax, ["early", "midyear"]):
    Xr, yr, _ = M.xy(test, mode, "reg"); pr = np.clip(reg_best[mode].predict(Xr), 0, 20)
    a.scatter(yr, pr, alpha=.5, c=["#d1495b" if v == 0 else "#2b59c3" for v in yr]); a.plot([0, 20], [0, 20], "k--")
    a.set_xlabel("actual G3"); a.set_ylabel("predicted G3"); a.set_title(f"{mode}: RMSE {np.sqrt(np.mean((yr - pr) ** 2)):.2f}")
save(fig, "fig24_regression"); plt.show()
"""),
md("""
**Interpretation.** Early-warning regression reduces RMSE from 3.8 (predicting the mean) to ≈3.2 (R² ≈ 0.30). Its
predictions are compressed towards the mean, so it cannot see who will reach 18 or drop to 0. Mid-year regression
reaches RMSE ≈1.25 and R² ≈0.89, with about 93% of predictions within ±2 points. The nine zero-grade test records account for 29% of the early sum of squared errors and 15% with grades. We cannot infer why a grade was zero. Tree ensembles performed better than Ridge here.
"""),
md("## 7. Consistency with the deployed artifacts"),
code("""
saved = json.load(open(C.ARTIFACTS_DIR / "metrics.json"))
for mode, model in [("early", best_early), ("midyear", best_mid)]:
    nb = M.evaluate_classifier(model, test, mode)["macro_f1"]
    dep = joblib.load(C.MODELS_DIR / f"classifier_{mode}.joblib")
    dep_score = M.evaluate_classifier(dep, test, mode)["macro_f1"]
    print(f"{mode}: notebook {best_name if mode=='early' else best_mid_name} test macro-F1 {nb:.4f} | deployed "
          f"{saved['modes'][mode]['best_classifier']} {dep_score:.4f} | metrics.json {saved['modes'][mode]['best_classifier_test']['macro_f1']:.4f}")
"""),
md("""
The notebook reproduces the deployed models exactly (same code, same seeds, same split).

## 8. Summary
| | Early warning | Mid-year |
|---|---|---|
| Classifier | tuned Gradient Boosting | tuned Random Forest |
| Test macro-F1 (baseline 0.22) | ≈0.53 | ≈0.84 |
| Test High-risk recall | ≈0.54 (higher with a lower threshold) | ≈0.87 |
| Test ROC-AUC | ≈0.72 | ≈0.96 |
| Regressor | Random Forest, RMSE ≈3.2 (baseline 3.8) | Random Forest, RMSE ≈1.25, R² ≈0.89 |
"""),
]
