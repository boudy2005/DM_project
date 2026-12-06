"""Build the presentation deck (reports/Project_Presentation.pptx) from artifacts and figures.

    python scripts/build_slides.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

from studentrisk import config as C  # noqa: E402

M = json.loads((C.ARTIFACTS_DIR / "metrics.json").read_text())
INFO = json.loads((ROOT / "docs" / "project_info.json").read_text(encoding="utf-8"))
E, MID = M["modes"]["early"], M["modes"]["midyear"]
FIG = C.FIGURES_DIR
NAVY = RGBColor(0x1F, 0x3A, 0x68)
GREY = RGBColor(0x55, 0x55, 0x55)
RED = RGBColor(0xD1, 0x49, 0x5B)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size=18, bold_first=False, color=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = line.startswith("- ")
        para.text = ("• " + line[2:]) if bullet else line
        para.font.size = Pt(size)
        para.space_after = Pt(6)
        if color:
            para.font.color.rgb = color
        if bold_first and i == 0:
            para.font.bold = True
    return tb


def slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    t = text(s, 0.5, 0.25, 12.3, 0.8, title, size=30)
    t.text_frame.paragraphs[0].font.bold = True
    t.text_frame.paragraphs[0].font.color.rgb = NAVY
    if subtitle:
        text(s, 0.5, 0.95, 12.3, 0.5, subtitle, size=15, color=GREY)
    return s


def image(s, name, x, y, w=None, h=None):
    path = str(FIG / f"{name}.png")
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def tbl(s, rows, x, y, w, col_w=None, size=12):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.35 * len(rows)))
    t = shape.table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            cell = t.cell(i, j)
            cell.text = str(v)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.bold = i == 0
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
    return t


f3 = lambda v: f"{v:.3f}"  # noqa: E731

# 1 title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 1.8, 11.7, 1, "AIE323 Data Mining · Project 3", size=20, color=GREY)
t = text(s, 0.8, 2.4, 11.7, 1.5, "Student Academic Performance & Risk Analysis", size=40)
t.text_frame.paragraphs[0].font.bold = True; t.text_frame.paragraphs[0].font.color.rgb = NAVY
text(s, 0.8, 3.6, 11.7, 1, "Risk classification · grade regression · behaviour clustering · deployed web app · AI assistant · what-if simulator", size=18)
text(s, 0.8, 4.6, 11.7, 1.6, [" · ".join(m["name"] for m in INFO["team"]), f"App: {INFO['deployment_url']}", f"Code: {INFO['repo_url']}"], size=14, color=GREY)

# 2 problem
s = slide("Problem & objectives")
text(s, 0.6, 1.5, 12, 5, [
    "Goal: spot students likely to FAIL early enough to help them.",
    "- Classify risk: High (G3 0-9, fails) · Medium (10-13) · Low (14-20)",
    "- Predict the final grade G3 (0-20)",
    "- Discover student behaviour groups (clustering)",
    "- Explain every prediction; deploy as an interactive app",
    "- Bonus: grounded AI assistant + what-if simulator",
    "Ethics: estimates are NOT definitive judgments and do not establish causes; they are a prompt for a supportive conversation.",
], size=20)

# 3 dataset
s = slide("Dataset: UCI Student Performance", "Cortez & Silva (2008) · two Portuguese schools · 2005-2006 · CC BY 4.0")
tbl(s, [["Item", "Value"], ["Records", "1,044 = 395 Math + 649 Portuguese (combined, +subject)"],
        ["Students", "662 distinct; 382 appear in both subjects -> grouped splits"],
        ["Inputs", "30 attributes: demographic, family, academic, lifestyle (17 categorical, 13 ordinal/count)"],
        ["Grades", "G1, G2 (period grades), G3 final (target)"], ["Quality", "no missing values, no duplicates"],
        ["Risk mix", "High 22% · Medium 50% · Low 28%"]], 0.6, 1.6, 7.2, [1.6, 5.6], size=14)
image(s, "fig02_risk_balance", 8.0, 1.6, w=5.0)

# 4-5 EDA
s = slide("EDA (1/2): what drives final grades?", "13 visualisations with interpretations in notebook 01")
image(s, "fig05_failures", 0.4, 1.5, w=6.3)
image(s, "fig06_study_higher", 6.8, 1.5, w=6.3)
text(s, 0.6, 4.3, 12, 3, ["- Past failures: pass rate 85% -> 52% -> ≈30%  (strongest non-grade signal, ρ = −0.41)",
                          "- No higher-education plans: only 48% pass (vs 81%)",
                          "- Study time helps up to 5-10 h/week, then plateaus",
                          "- Math is harder: 33% High risk vs 15% in Portuguese"], size=17)
s = slide("EDA (2/2): data quirks that shaped our design")
image(s, "fig03_zero_grades", 0.4, 1.4, w=6.5)
image(s, "fig12_grade_progression", 7.0, 1.4, w=5.9)
text(s, 0.6, 4.4, 12, 3, ["- All 53 G3 = 0 records have 0 recorded absences -> probable dropouts (kept as genuine failures)",
                          "- G2 vs G3 correlation 0.95 -> two scenarios: EARLY WARNING (no grades) and MID-YEAR (G1, G2)",
                          "- Absences: skew 3.7 and non-monotonic -> log transform + tree models",
                          "- School support goes with LOWER grades -> selection effect, not a cause"], size=17)

# 6 prep & leakage
s = slide("Preprocessing & leakage prevention")
text(s, 0.6, 1.4, 6.3, 5.5, [
    "Risk thresholds: official pass mark 10/20 + Erasmus scale (F | D-C | B-A), not data tertiles (they differ by subject)",
    "- No imputation needed (imputer kept for CSV uploads)",
    "- Outliers kept; log1p(absences)",
    "- One-hot nominal / yes-no; scale ordinal & counts",
    "Leakage-safe by design:",
    "- Hold-out 20% test, stratified + grouped by student",
    "- All steps inside a scikit-learn Pipeline",
    "- Grouped 5-fold CV for tuning; test never chooses",
    "- G1/G2 excluded from early-warning model"], size=16)
image(s, "fig14_thresholds", 7.0, 1.5, w=6.0)

# 7 FE & selection
s = slide("Feature engineering & selection")
text(s, 0.6, 1.4, 5.6, 5.5, [
    "7 engineered features (+2 mid-year):",
    "- alc_weekly, parent_edu_max, support_total",
    "- social_score, log_absences, study_social_ratio",
    "- any_failure; grade_trend, grade_avg",
    "Result (grouped CV, tuned model):",
    "- Engineering: macro-F1 0.548 -> 0.562, recall 0.58 -> 0.62",
    "- Filter / wrapper / embedded / PCA: none beat the full set",
    "-> deploy the full engineered set"], size=16)
image(s, "fig16_feature_selection", 6.4, 1.5, w=6.6)

# 8 algorithms
s = slide("Algorithms & cross-validated comparison", "Baseline + 6 classifiers · class_weight='balanced' · grouped stratified 5-fold CV")
rows = [["Model", "CV macro-F1", "High-risk recall"]] + [[r["model"], f3(r["macro_f1"]), f3(r["high_risk_recall"])] for r in E["cv_classifiers"]]
tbl(s, rows, 0.6, 1.6, 6.0, [3.4, 1.3, 1.3], size=13)
image(s, "fig18_cv_early", 6.9, 1.6, w=6.1)
text(s, 0.6, 5.2, 12, 2, ["Regression of G3: mean baseline, Ridge, Random Forest, Gradient Boosting · Clustering: K-Means vs Ward"], size=15)

# 9 tuning & results
s = slide("Tuning & held-out test results", "GridSearchCV (grouped) · selection on CV: ties (<0.01) broken by High-risk recall")
tbl(s, [["", "Baseline", f"Early: {E['best_classifier']}", f"Mid-year: {MID['best_classifier']}"],
        ["Macro-F1", f3(E["baseline_classifier_test"]["macro_f1"]), f3(E["best_classifier_test"]["macro_f1"]), f3(MID["best_classifier_test"]["macro_f1"])],
        ["High-risk recall", "0.000", f3(E["best_classifier_test"]["high_risk_recall"]), f3(MID["best_classifier_test"]["high_risk_recall"])],
        ["ROC-AUC", "0.500", f3(E["best_classifier_test"]["roc_auc_ovr"]), f3(MID["best_classifier_test"]["roc_auc_ovr"])],
        ["G3 RMSE (regression)", f"{E['baseline_regressor_test']['rmse']:.2f}", f"{E['best_regressor_test']['rmse']:.2f} ({E['best_regressor']})",
         f"{MID['best_regressor_test']['rmse']:.2f} ({MID['best_regressor']})"],
        ["G3 R²", "0.00", f3(E["best_regressor_test"]["r2"]), f3(MID["best_regressor_test"]["r2"])]],
    0.6, 1.6, 7.4, [2.2, 1.4, 1.9, 1.9], size=13)
image(s, "fig19_confusion_early", 8.2, 1.6, w=4.9)
text(s, 0.6, 4.4, 7.4, 2.5, ["- Errors are almost always between neighbouring classes",
                             "- Early prediction is hard: questionnaire answers ≠ events during the year",
                             "- Mid-year: grades make the model far more accurate"], size=15)

# 10 error analysis & threshold
s = slide("Error analysis & decision threshold")
image(s, "fig20_threshold_early", 0.4, 1.4, w=8.0)
text(s, 8.6, 1.4, 4.5, 5.5, ["Missed failing students (21/46):",
                             "- 95% had no past failure",
                             "- 90% want higher education",
                             "- mostly G3 7-9 (near pass)",
                             "Threshold P(High) ≥ 0.30:",
                             "- recall 0.54 -> 0.65",
                             "- at 0.20: recall 0.87",
                             "Cheap intervention -> prefer recall"], size=15)

# 11 interpretation
s = slide("Interpretation: global & local explanations")
image(s, "fig21_importance_early", 0.4, 1.4, w=6.4)
text(s, 7.0, 1.4, 6.0, 5.5, ["Permutation importance (test set):",
                             "- failures dominates; then school, sex, Medu, schoolsup, subject, higher, alcohol",
                             "- Mid-year: G2 >> G1 >> everything else",
                             "Local explanation in the app:",
                             "- reset each input to a typical value -> change in P(High) / predicted grade",
                             "- red raises risk, teal lowers it",
                             "Importance ≠ causation (schoolsup is a marker)"], size=15)

# 12 clustering
s = slide("Clustering: four behaviour groups (grades not used)",
          f"K-Means k=4 · silhouette {M['clustering']['silhouette_kmeans']:.3f} · ARI vs Ward {M['clustering']['ari_kmeans_vs_agglomerative']:.2f}")
prof = sorted(M["clustering"]["profiles"], key=lambda r: r["high_risk_rate"])
tbl(s, [["Group", "Share", "Mean G3", "High risk"]] + [[r["name"], f"{r['share']:.0%}", f"{r['mean_G3']:.1f}", f"{r['high_risk_rate']:.0%}"] for r in prof],
    0.6, 1.6, 6.4, [3.7, 0.9, 0.9, 0.9], size=13)
image(s, "fig25_k_selection", 7.2, 1.5, w=5.9)
text(s, 0.6, 4.2, 12, 2.5, ["- Found without grades, yet High-risk rates range 15% -> 52%",
                            "- Low silhouette: behaviour is a continuum; groups are summaries, stable across two algorithms",
                            "- Every new student is assigned a group in the app"], size=15)

# 13 insights
s = slide("Actionable insights")
text(s, 0.6, 1.4, 12.2, 5.8, [
    "1. Prior failure -> automatic monitoring from day one (pass 85% -> 52%)",
    "2. No higher-education plans -> mentoring for the 'Disengaged' 9% (52% High risk)",
    "3. Re-score with the mid-year model after every grading period (macro-F1 0.53 -> 0.84)",
    "4. Track in-year engagement: 95% of missed failures had no warning history; dropouts are invisible",
    "5. Well-being programmes for the 'Social / high-alcohol' 24% (27% High risk)",
    "6. Extra tutoring capacity for Math (33% High risk vs 15%)",
    "7. Use a recall-oriented flag threshold (0.30: recall 0.54 -> 0.65)",
    "8. Evaluate support programmes causally, not by raw correlation"], size=18)

# 14 deployment
s = slide("Deployment: Streamlit web app", INFO["deployment_url"])
text(s, 0.6, 1.5, 12, 5.5, [
    "- Home & Explore: KPIs, interactive charts, filters, heatmaps",
    "- Single student: manual form -> risk probabilities, grade ± error, group, explanations",
    "- Batch CSV: original UCI files accepted; row-level validation; scored download",
    "- Student groups, Model performance dashboards (computed from saved artifacts)",
    "- What-if simulator & AI assistant (bonus)",
    "Engineering: saved scikit-learn pipelines (identical preprocessing), schema validation, graceful errors,",
    "37 automated tests (leakage, metric reproduction, validation, assistant, every page renders)"], size=18)

# 15 bonus assistant
s = slide("Bonus 1: Smart Data Mining Assistant")
text(s, 0.6, 1.4, 6.2, 5.5, ["9 grounded tools compute every answer from data / metrics / models",
                             "- Grounded engine (no key) or Claude (claude-opus-5-5) via tool use",
                             "- Claude may only state numbers returned by tools; fallback on API errors",
                             "- Each answer shows its evidence (tool calls + raw results)",
                             "- Out-of-scope -> no invented answer",
                             "Verified: 19/19 facts across 8 questions vs pandas on the raw CSVs"], size=16)
tbl(s, [["Question", "Answer = ground truth"], ["Records / High risk?", "1044 / 230 (22.0%)"],
        ["Past failures -> High risk?", "183 -> 101 (55.2%)"], ["Mean G3 by study time", "10.58 / 11.34 / 12.49 / 12.27"],
        ["Best model?", f"{E['best_classifier']} (macro-F1 {f3(E['best_classifier_test']['macro_f1'])})"]], 7.0, 1.6, 6.0, [2.6, 3.4], size=13)

# 16 bonus what-if
s = slide("Bonus 2: What-if simulator", "Real models re-run on original vs modified inputs · predictions do not establish causation")
image(s, "fig29_whatif_scenarios", 0.4, 1.5, w=7.4)
text(s, 8.0, 1.5, 5.1, 5.5, ["A. Habit changes, 2 failures: P(High) 0.61 -> 0.54 (history dominates)",
                             "B. Absences 30 -> 0: risk unchanged, grade +0.7",
                             "C. Add support: unchanged (selection effect!)",
                             "D. Heavy social life: grade −1.1, group changes",
                             "E. G2 12 -> 7: Medium -> High",
                             "Also: sensitivity curves, group interventions, threshold trade-off"], size=14)

# 17 limitations
s = slide("Limitations")
text(s, 0.6, 1.4, 12, 5.8, [
    "- Small, local, 2005-2006 data (662 students, 2 schools) -> limited generalisation",
    "- Early warning only macro-F1 ≈0.53; half of failing students missed at the default threshold",
    "- Self-reported, coarse 1-5 questionnaire answers, collected once",
    "- Associational models: confounding & selection effects (school support)",
    "- Weak cluster structure (silhouette ≈0.12)",
    "- Reconstructed student identity (9 colliding keys, handled conservatively)",
    "- App: no auth, no drift monitoring, uncalibrated probabilities"], size=18)

# 18 future work
s = slide("Future work: prioritised plan (impact × feasibility)")
tbl(s, [["#", "Improvement", "How", "Success metric"],
        ["1", "Calibrated, cost-sensitive threshold", "CalibratedClassifierCV + CV-chosen cost-minimising threshold", "Brier score; High-risk recall > 0.54 at stated precision"],
        ["2", "In-year engagement signals", "weekly attendance / LMS activity windows; dropout model", "recall on G3 = 0 cases; weeks of advance warning"],
        ["3", "External / temporal validation + fairness", "train GP -> test MS, later cohorts; per-group recall", "in- vs out-of-domain gap; recall gap < 5 points"],
        ["4", "Ordinal-aware models", "ordinal logistic / quantile boosting", "High↔Low error rate; macro-F1 not lower"],
        ["5", "SHAP explanations", "TreeExplainer, grouped one-hot, waterfall in app", "teacher study: accuracy & time"],
        ["6", "Production hardening", "auth, logging, PSI drift alerts, model registry, CI", "alerts on synthetic drift; CI gates"]],
    0.5, 1.5, 12.3, [0.5, 3.3, 4.8, 3.7], size=13)

# 19 demo / thanks
s = slide("Live demo & questions")
text(s, 0.6, 1.6, 12, 4, ["Demo path: Home -> Single student -> Batch CSV -> Student groups -> What-if -> AI assistant (Verify tab)",
                          f"App: {INFO['deployment_url']}", f"Repository: {INFO['repo_url']}", "Thank you!"], size=20)

out = ROOT / "reports" / "Project_Presentation.pptx"
prs.save(out)
print("wrote", out, len(prs.slides), "slides")
