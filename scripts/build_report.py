"""Build the PDF project report from the saved artifacts and figures.

    python scripts/build_report.py

Links (deployment URL, GitHub repo) and team names are read from docs/project_info.json so
they can be filled in after deployment without touching the code.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

from studentrisk import config as C  # noqa: E402

FIG = C.FIGURES_DIR
import html  # noqa: E402

INFO = {k: (html.escape(v) if isinstance(v, str) else v)
        for k, v in json.loads((ROOT / "docs" / "project_info.json").read_text(encoding="utf-8")).items()}
M = json.loads((C.ARTIFACTS_DIR / "metrics.json").read_text())
E, MID = M["modes"]["early"], M["modes"]["midyear"]

# Unicode-capable font (matplotlib ships DejaVu Sans, so this works on every machine)
import matplotlib  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.lib.fonts import addMapping  # noqa: E402

_fd = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(_fd / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_fd / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(_fd / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-BoldOblique", str(_fd / "DejaVuSans-BoldOblique.ttf")))
addMapping("DejaVu", 0, 0, "DejaVu"); addMapping("DejaVu", 1, 0, "DejaVu-Bold")
addMapping("DejaVu", 0, 1, "DejaVu-Oblique"); addMapping("DejaVu", 1, 1, "DejaVu-BoldOblique")

ss = getSampleStyleSheet()
for _st in ss.byName.values():
    _st.fontName = "DejaVu-Bold" if "Heading" in _st.name or _st.name == "Title" else "DejaVu"
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f3a68"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1f3a68"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=4)
SM = ParagraphStyle("SM", parent=B, fontSize=8.2, leading=10.5, textColor=colors.HexColor("#444444"))
CAP = ParagraphStyle("CAP", parent=SM, alignment=TA_CENTER, spaceAfter=8)
TC = ParagraphStyle("TC", parent=B, fontSize=8.2, leading=10, spaceAfter=0)


def p(t, st=B):
    return Paragraph(t, st)


def bullets(items):
    return [p("• " + i) for i in items]


def fig(name, width=16, caption=None):
    path = FIG / f"{name}.png"
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width * cm, width * cm * ratio
    out = [img]
    if caption:
        out.append(p(caption, CAP))
    return KeepTogether(out)


def table(rows, widths=None, header=True, font=8.2):
    data = [[Paragraph(str(c), TC) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b7c3")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("FONTSIZE", (0, 0), (-1, -1), font),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe6f2"))]
    t.setStyle(TableStyle(style))
    return t


def f3(x):
    return f"{x:.3f}"


def build():
    story = []
    # ---------------------------------------------------------------- title
    story += [Spacer(1, 2.2 * cm),
              p("AIE323 Data Mining - Final Project", ParagraphStyle("t0", parent=H2, alignment=TA_CENTER)),
              p("Student Academic Performance &amp; Risk Analysis", ParagraphStyle("t1", parent=H1, fontSize=22, alignment=TA_CENTER, leading=28)),
              p("Project 3 · UCI Student Performance dataset · with Bonus Tasks (AI Assistant, What-If Analysis)",
                ParagraphStyle("t2", parent=B, alignment=TA_CENTER)),
              Spacer(1, 1 * cm)]
    team = INFO.get("team", [])
    story.append(table([["Team member", "Student ID"]] + [[html.escape(m.get("name", "")), html.escape(m.get("id", ""))] for m in team], [9, 5]))
    story += [Spacer(1, 0.8 * cm),
              table([["Live application", INFO.get("deployment_url", "")],
                     ["GitHub repository", INFO.get("repo_url", "")],
                     ["Course", "AIE323 Data Mining - Alamein International University"],
                     ["Instructor / TA", INFO.get("instructor", "")]], [4, 10], header=False),
              Spacer(1, 0.8 * cm),
              p("<b>Abstract.</b> We combine the UCI Mathematics and Portuguese student records (1,044 records, 662 distinct "
                "students) to (1) classify each student's risk of failing (High / Medium / Low, from the official 10/20 pass mark), "
                "(2) predict the final grade G3, and (3) discover behaviour groups with clustering. A leakage-safe pipeline "
                "(student-grouped splits, all preprocessing inside scikit-learn pipelines) compares a baseline with six classifiers "
                "and three regressors in two scenarios: <i>early warning</i> (no grades) and <i>mid-year</i> (with G1/G2). "
                f"The tuned {E['best_classifier']} reaches a test macro-F1 of {f3(E['best_classifier_test']['macro_f1'])} without "
                f"grades (baseline {f3(E['baseline_classifier_test']['macro_f1'])}), and the {MID['best_classifier']} reaches "
                f"{f3(MID['best_classifier_test']['macro_f1'])} at mid-year; grade regression achieves RMSE "
                f"{MID['best_regressor_test']['rmse']:.2f} (R² {MID['best_regressor_test']['r2']:.2f}). K-Means finds four behaviour groups "
                "whose High-risk rates range from 15% to 52%. Everything is deployed in a Streamlit app with manual and CSV "
                "scoring, local explanations, a grounded AI assistant and a what-if simulator.")]
    story.append(PageBreak())

    # ---------------------------------------------------------------- 1 intro
    story += [p("1. Problem and objectives", H1),
              p("Schools want to identify students who are likely to fail early enough to help them. The project builds an "
                "end-to-end data mining application that: classifies academic <b>risk categories</b>; predicts the <b>numerical "
                "final grade</b>; discovers <b>student behaviour groups</b>; explains its predictions; and is deployed as an "
                "interactive web app. Because a risk estimate concerns real young people, the app states on every page that "
                "estimates are <b>not definitive judgments</b> and do not establish causes.")]

    # ---------------------------------------------------------------- 2 data
    story += [p("2. Dataset understanding", H1),
              table([["Item", "Description"],
                     ["Source", "UCI ML Repository #320 - Student Performance (Cortez &amp; Silva, 2008), CC BY 4.0"],
                     ["Collection", "School reports + questionnaires, two Portuguese secondary schools (GP, MS), 2005-2006"],
                     ["Files", "student-mat.csv (395 rows), student-por.csv (649 rows); combined to 1,044 rows + 'subject' attribute"],
                     ["Attributes", "30 inputs: 17 categorical (8 yes/no, 4 binary codes, 5 nominal) + 13 ordinal/count integers; 3 grades G1, G2, G3 (0-20)"],
                     ["Targets", "Regression: G3. Classification: risk_level = High (G3 0-9) / Medium (10-13) / Low (14-20)"],
                     ["Quality", "No missing values, no exact duplicates; G1/G2 stored as strings in the math file (cast to int)"],
                     ["Identity", "382 students appear in both files (identified by 13 attributes) -> student_id used to group splits"]],
                    [3, 14]),
              Spacer(1, 4),
              p("Attribute groups: <b>demographic</b> (school, sex, age, address, family size, parents' status, guardian), "
                "<b>family</b> (parents' education and jobs, family relations and support), <b>academic</b> (study time, past failures, "
                "absences, school support, paid classes, higher-education plans, travel time) and <b>lifestyle</b> (activities, internet, "
                "romantic relationship, free time, going out, workday and weekend alcohol, health).")]

    # ---------------------------------------------------------------- 3 EDA
    story += [p("3. Exploratory data analysis (13 figures in notebook 01)", H1),
              fig("fig01_g3_distribution", 16, "Fig 1. G3 distribution: Math is harder (mean 10.4 vs 11.9; pass 67% vs 85%); 53 records have G3 = 0."),
              p("The full notebook contains 13 visualisations with written interpretations. The most important findings:"),
              *bullets([
                  "<b>Class balance</b>: High 22%, Medium 50%, Low 28%; High risk is twice as frequent in Math (33%) as in Portuguese (15%).",
                  "<b>Zero grades are probable dropouts</b>: all 53 G3 = 0 records have zero recorded absences, against a third of the others, and a normal G1.",
                  "<b>Grades dominate</b>: Spearman correlation with G3 is 0.95 for G2 and 0.88 for G1, so we build two scenarios. Without grades, the "
                  "strongest correlate is failures (−0.41), then Medu (+0.24), studytime and Fedu (+0.19), and alcohol (−0.15 to −0.17).",
                  "<b>Failures</b>: pass rate 85% with none, 52% after one, ≈30% after three. <b>Higher-education plans</b>: 48% pass without vs 81% with.",
                  "<b>Absences</b> are skewed (median 2, max 75) and non-monotonic: zero-absence students pass less often than those with 1-4 absences.",
                  "<b>Going out</b> has an inverted-U relationship with G3; <b>alcohol</b> declines steadily; <b>school support</b> goes with lower grades (selection effect).",
              ]),
              fig("fig05_failures", 15, "Fig 2. Past failures vs final grade and risk mix."),
              fig("fig04_correlation", 11.5, "Fig 3. Spearman correlation matrix of ordinal / numeric attributes."),
              ]

    # ---------------------------------------------------------------- 4 prep
    fs = pd.DataFrame(M["feature_selection_early"]["results"])
    story += [p("4. Data preparation and feature engineering", H1),
              p("4.1 Cleaning, outliers and risk categories", H2),
              *bullets([
                  "No imputation was required; a <i>SimpleImputer</i> stays in the pipeline as a safety net for uploaded CSVs. No rows were removed.",
                  "<b>Outliers kept</b>: absences (54 IQR outliers) are plausible, so we use log1p (skew 3.74 -> 0.17). G3 = 0 records are kept as genuine failures; "
                  "removing them would hide the hardest cases. Age 20-22 (14 rows) is valid and scaled.",
                  "<b>Risk thresholds</b> follow the institution: 10/20 is the Portuguese pass mark, and the authors' Erasmus scale (F 0-9, D-C 10-13, "
                  "B-A 14-20) gives High / Medium / Low. Data-driven tertiles were rejected because they differ by subject and ignore the real pass rule.",
              ]),
              p("4.2 Leakage prevention", H2),
              *bullets([
                  "Hold-out test set (20%, 209 records) created once with <i>StratifiedGroupKFold</i>: stratified by risk, grouped by student_id (0 shared students).",
                  "Feature engineering, imputation, scaling, encoding and feature selection all live inside a scikit-learn <i>Pipeline</i> fitted on training folds only.",
                  "Grouped 5-fold CV for comparison and tuning; the test set is never used to select a model. G1/G2 are excluded from the early-warning model.",
                  "A naive (ungrouped) CV gave practically the same score as grouped CV (0.838 vs 0.843). We report this negative result honestly; grouping is kept because it guarantees evaluation on unseen students.",
              ]),
              p("4.3 Encoding, scaling and engineered features", H2),
              p("Nominal and yes/no attributes are one-hot encoded (binary -> single 0/1 column, unknown categories ignored); "
                "ordinal/count attributes keep their order and are standardised. Seven engineered features: "
                "<i>alc_weekly</i> = (5·Dalc+2·Walc)/7, <i>parent_edu_max</i>, <i>support_total</i>, <i>social_score</i> = goout+freetime, "
                "<i>log_absences</i>, <i>study_social_ratio</i> = studytime/goout, <i>any_failure</i>; plus <i>grade_trend</i> = G2−G1 and "
                "<i>grade_avg</i> in mid-year mode. They are computed by a stateless transformer inside the pipeline (31 raw inputs -> 51 model features)."),
              p("4.4 Feature selection / reduction comparison (early warning, tuned model, grouped CV)", H2),
              table([["Variant", "# features", "CV macro-F1", "± std", "High-risk recall"]] +
                    [[r.variant, r.n_features, f3(r.macro_f1), f3(r.macro_f1_std), f3(r.high_risk_recall)] for r in fs.itertuples()],
                    [7.5, 2, 2.3, 1.7, 2.8]),
              p("Engineered features give a modest gain (0.548 -> 0.562, recall 0.58 -> 0.62; smaller than the fold std, same direction in an "
                "SVM run). No filter, wrapper, embedded or PCA variant beats the full engineered set, and PCA needs 29 of 51 components for 95% "
                "of the variance, so the full engineered set is deployed.", SM),
              ]

    # ---------------------------------------------------------------- 5 models
    def cv_rows(mode):
        return [[r["model"], f3(r["macro_f1"]), f3(r["macro_f1_std"]), f3(r["balanced_acc"]), f3(r["high_risk_recall"])]
                for r in M["modes"][mode]["cv_classifiers"]]

    story += [PageBreak(), p("5. Data mining algorithms", H1),
              p("<b>Classification</b>: Dummy (most frequent) baseline, Logistic Regression (linear, interpretable), Decision Tree "
                "(rules, interactions), Random Forest (bagging, robust), Gradient Boosting (HistGB, strong on tabular data), SVM-RBF (kernel), "
                "k-NN (similarity). Imbalance: <i>class_weight='balanced'</i>; SMOTE was not used because interpolating ordinal Likert answers "
                "creates unrealistic values. <b>Regression</b>: mean baseline, Ridge, Random Forest, Gradient Boosting. <b>Clustering</b>: "
                "K-Means with Ward agglomerative clustering as a comparison."),
              p("5.1 Grouped 5-fold CV - early warning (default hyper-parameters)", H2),
              table([["Model", "macro-F1", "± std", "balanced acc.", "High-risk recall"]] + cv_rows("early"), [5.5, 2.4, 2, 2.6, 3]),
              fig("fig18_cv_early", 13.5, "Fig 4. CV comparison, early warning."),
              p("5.2 Hyper-parameter tuning (GridSearchCV, grouped stratified 5-fold, refit = macro-F1)", H2),
              table([["Mode", "Model", "Best parameters", "CV macro-F1", "CV High recall", "Test macro-F1"]] +
                    [["mid-year" if mode == "midyear" else mode, r["model"], ", ".join(f"{k}={v}" for k, v in r["best_params"].items()), f3(r["cv_macro_f1"]),
                      f3(r["cv_high_risk_recall"]), f3(r["test"]["macro_f1"])]
                     for mode in ("early", "midyear") for r in M["modes"][mode]["tuned_classifiers"]],
                    [1.9, 3.2, 6.1, 1.9, 2.1, 1.9]),
              p("<b>Selection rule (training CV only)</b>: models within 0.01 macro-F1 of the best are tied (about half the fold std); "
                "ties are broken by CV High-risk recall because missing a failing student is the costliest error. Selected: "
                f"<b>{E['best_classifier']}</b> (early) and <b>{MID['best_classifier']}</b> (mid-year).", SM),
              ]

    # ---------------------------------------------------------------- 6 evaluation
    def test_row(name, t):
        return [name, f3(t["accuracy"]), f3(t["balanced_accuracy"]), f3(t["macro_f1"]), f3(t["high_risk_recall"]),
                f3(t["high_risk_precision"]), f3(t["roc_auc_ovr"])]

    story += [p("6. Evaluation, interpretation and error analysis", H1),
              p("6.1 Held-out test set (209 records, unseen students)", H2),
              table([["Model", "Accuracy", "Bal. acc.", "Macro-F1", "High recall", "High precision", "ROC-AUC"],
                     test_row("Baseline", E["baseline_classifier_test"]),
                     test_row(f"Early: {E['best_classifier']}", E["best_classifier_test"]),
                     test_row(f"Mid-year: {MID['best_classifier']}", MID["best_classifier_test"])],
                    [4.6, 1.9, 1.9, 1.9, 1.9, 2.2, 1.8]),
              Spacer(1, 4),
              table([["Regression (G3)", "RMSE", "MAE", "R²", "within ±2", "same risk class"]] +
                    [[f"{lab}: {m_[key]}", f"{m_[t]['rmse']:.2f}", f"{m_[t]['mae']:.2f}", f3(m_[t]["r2"]),
                      f"{m_[t]['within_2_points']:.0%}", f"{m_[t]['category_agreement']:.0%}"]
                     for lab, m_ in (("Early", E), ("Mid-year", MID)) for key, t in (("best_regressor", "best_regressor_test"),)] +
                    [["Mean baseline", f"{E['baseline_regressor_test']['rmse']:.2f}", f"{E['baseline_regressor_test']['mae']:.2f}",
                      f3(E["baseline_regressor_test"]["r2"]), f"{E['baseline_regressor_test']['within_2_points']:.0%}", "-"]],
                    [5, 1.8, 1.8, 1.8, 2.2, 2.8]),
              fig("fig19_confusion_early", 13, "Fig 5. Early-warning confusion matrix: errors are almost always between neighbouring classes."),
              fig("fig20_threshold_early", 16, "Fig 6. ROC / PR for High vs rest and recall-precision vs flag threshold."),
              p("<b>Threshold trade-off.</b> The default rule catches 54% of failing students; flagging at P(High) ≥ 0.30 raises recall to 65% "
                "(precision 0.42) and at 0.20 to 87% (precision 0.36). Because the intervention is a supportive conversation, schools should "
                "prefer a higher-recall setting; the app's what-if page exposes this trade-off."),
              p("<b>Error analysis.</b> 21 of 46 failing test students are missed at the default threshold. 95% of them have no past failure "
                "and 90% want higher education, i.e. they look average at the start of the year; most fail narrowly (G3 7-9), and only 3 are "
                "G3 = 0 dropouts. 80% of the correctly flagged students have past failures. Math is harder to predict (error 53% vs 43%). "
                "In regression, G3 = 0 dropouts produce the largest errors in both modes."),
              fig("fig21_importance_early", 11, "Fig 7. Permutation importance (test set, early warning)."),
              p("<b>Interpretation.</b> Failures dominate the early model, followed by school, sex, mother's education, school support, subject, "
                "higher-education plans and alcohol; in mid-year mode G2 and G1 dominate. Every prediction in the app also gets a local "
                "explanation: each input is reset to a typical training value and the change in P(High) or predicted grade is shown."),
              fig("fig24_regression", 15, "Fig 8. Predicted vs actual G3 (red = actual 0, i.e. dropouts)."),
              ]

    # ---------------------------------------------------------------- 7 clustering
    cl = pd.DataFrame(M["clustering"]["profiles"])
    story += [p("7. Clustering student behaviour groups", H1),
              p("K-Means on 17 standardised behaviour features (grades and demographics excluded; absences log-transformed). k was chosen "
                "with elbow, silhouette, Davies-Bouldin and agreement with Ward clustering: <b>k = 4</b> has the highest K-Means silhouette "
                f"({M['clustering']['silhouette_kmeans']:.3f}), the same silhouette as Ward ({M['clustering']['silhouette_agglomerative']:.3f}) "
                f"and strong agreement with it (ARI {M['clustering']['ari_kmeans_vs_agglomerative']:.2f}). The low silhouette shows behaviour is "
                "a continuum; the groups are useful summaries rather than sharply separated types."),
              table([["Group", "Share", "Mean G3", "Pass rate", "High risk", "Distinctive behaviour"]] +
                    [[r["name"], f"{r['share']:.0%}", f"{r['mean_G3']:.2f}", f"{r['pass_rate']:.0%}", f"{r['high_risk_rate']:.0%}", r["description"]]
                     for r in cl.sort_values("high_risk_rate").to_dict("records")], [4.6, 1.3, 1.5, 1.6, 1.5, 6.5]),
              fig("fig27_cluster_heatmap", 16.5, "Fig 9. Cluster centroids (standard deviations from the mean)."),
              fig("fig28_clusters_pca_risk", 16, "Fig 10. Clusters in PCA space and risk mix per cluster."),
              ]

    # ---------------------------------------------------------------- 8 insights
    story += [p("8. Evidence-based, actionable insights", H1),
              table([["#", "Insight (evidence)", "Action"],
                     ["1", "Past failures are the strongest early signal: pass rate 85% -> 52% -> ≈30%; top permutation importance.",
                      "Enrol every student with a prior failure in monitoring at the start of the year."],
                     ["2", "Students without higher-education plans pass 48% of the time and form the 'Disengaged' cluster (52% High risk).",
                      "Career guidance and mentoring for this small (≈9%) group."],
                     ["3", f"Adding G1/G2 raises macro-F1 from {f3(E['best_classifier_test']['macro_f1'])} to {f3(MID['best_classifier_test']['macro_f1'])}; a G2 drop flips a student to High risk.",
                      "Re-score all students with the mid-year model immediately after each grading period."],
                     ["4", "95% of missed failing students had no prior failure; G3 = 0 dropouts (all with 0 recorded absences) cause the largest grade errors.",
                      "Add in-year engagement and attendance tracking as a separate dropout alert."],
                     ["5", "The 'Social / high-alcohol' cluster (24%) has 27% High risk vs 15% for 'Focused mainstream'; G3 falls 11.7 -> 10.4 with weekend alcohol.",
                      "Well-being and parent-communication programmes, evaluated by this cluster's pass rate."],
                     ["6", "Math has twice the High-risk share of Portuguese (33% vs 15%) and 38 of the 53 zero grades.",
                      "Put extra tutoring capacity into Math, especially at school MS (Math pass rate 63%)."],
                     ["7", "Threshold 0.30 raises High-risk recall from 54% to 65%.",
                      "Use a recall-oriented flag threshold, since the intervention is cheap."],
                     ["8", "School-supported students score lower (10.5 vs 11.5): support targets strugglers (selection effect).",
                      "Evaluate support programmes with before/after or matched comparisons, never raw correlations."]],
                    [0.6, 9.2, 7.2])]

    # ---------------------------------------------------------------- 9 deployment
    story += [p("9. Deployment - interactive web application", H1),
              p(f"Streamlit app, public at <b>{INFO.get('deployment_url', '')}</b>; source at <b>{INFO.get('repo_url', '')}</b>. "
                "Every page loads the saved pipelines (<i>models/*.joblib</i>) through one service class, so inference uses exactly the "
                "training preprocessing. Nothing is hard-coded: metrics, charts and answers are computed from artifacts at runtime."),
              table([["Page", "What it does"],
                     ["Home", "Dataset KPIs, risk distribution, method summary, ethics disclaimer"],
                     ["Explore the data", "Interactive filters; grade/risk by any attribute; two-attribute heatmaps; correlations"],
                     ["Single student", "Manual entry (or pre-fill from a test record), early or mid-year mode -> risk probabilities, predicted G3 with error range, behaviour group, local explanations"],
                     ["Batch CSV scoring", "Upload ;/, CSV (original UCI files work); row-level validation report; scored download; summary charts; accuracy if G3 present"],
                     ["Student groups", "Cluster profiles, PCA map, heatmap / radar, risk mix, k-selection evidence"],
                     ["Model performance", "CV and tuned comparisons, confusion matrix, ROC/PR, importance, feature selection, regression, error analysis"],
                     ["What-if simulator (bonus)", "Sliders on actionable inputs; guided scenarios; sensitivity curves; group interventions; decision threshold"],
                     ["AI assistant (bonus)", "Natural-language Q&amp;A grounded in project tools, with evidence and a live verification panel"]],
                    [4, 13]),
              p("<b>Validation and error handling</b>: every field is checked against a schema (allowed categories, integer ranges); invalid rows "
                "are skipped and listed with the reason, missing columns are reported, file size is limited, and yes/no case and subject "
                "aliases are normalised. <b>Testing</b>: 37 pytest tests cover leakage safety, reproduction of the training metrics from the "
                "saved models, validation, assistant grounding, what-if logic and headless rendering of every app page.")]

    # ---------------------------------------------------------------- 10 bonus
    story += [p("10. Bonus tasks", H1),
              p("10.1 Smart Data Mining Assistant", H2),
              p("Nine grounded tools (dataset overview, group statistics, correlation, model performance, feature importance, cluster summary, "
                "filtered statistics, scenario prediction with the real model, risk definitions) compute answers from the data, metrics and "
                "models at question time. Two engines share them: a deterministic intent router (default, no API key) and Claude "
                "(<i>claude-opus-5-5</i>) using the Anthropic tool-use API when a key is configured, with a system prompt that forbids any number "
                "not returned by a tool and automatic fallback to the grounded engine. Each answer shows its tool calls and raw results; "
                "out-of-scope questions get no invented answer."),
              table([["Question", "Assistant answer (key facts)", "Ground truth (pandas on raw CSV / artifacts)"],
                     ["How many students are in the dataset and how many are high risk?", "1044 records; High 230 (22.0%)", "len = 1044; (G3 &lt; 10).sum() = 230"],
                     ["How many students with past failures are high risk?", "183 records match; 101 are High risk (55.2%)", "failures ≥ 1: 183; of them G3 &lt; 10: 101"],
                     ["What is the average final grade by study time?", "10.58 / 11.34 / 12.49 / 12.27", "groupby(studytime).G3.mean() identical"],
                     ["Which model performed best?", f"{E['best_classifier']}, test macro-F1 {f3(E['best_classifier_test']['macro_f1'])}; mid-year {MID['best_classifier']}", "metrics.json identical"]],
                    [5.2, 5.6, 6.2]),
              p("An automated check (<i>assistant_checks.py</i>, also in the app's Verify tab and the test-suite) confirms 19 of 19 facts across "
                "8 questions.", SM),
              p("10.2 What-if analysis", H2),
              p("The simulator re-runs the deployed classifier, regressor and clusterer on original vs modified inputs (side-by-side probability "
                "bars, grade deltas, group change), sweeps one input over its range, applies changes to groups of real students, and lets the "
                "user move the High-risk flag threshold to see recall / precision / false alarms. A causation disclaimer is shown at the top."),
              fig("fig29_whatif_scenarios", 15, "Fig 11. Five demonstration scenarios: P(High) and predicted G3, original vs modified."),
              *bullets([
                  "<b>A, disengaged student changes habits</b>: P(High) 0.61 -> 0.54, still High. The two past failures, which cannot be undone, dominate the early model.",
                  "<b>B, absences 30 -> 0</b>: risk unchanged (≈0.08), grade +0.7. Absences are only weakly related to G3.",
                  "<b>C, add school support</b>: P(High) unchanged (0.39) because support marks strugglers in the data (selection effect), "
                  "not because support fails. This is the clearest example of why what-if results are not causal.",
                  "<b>D, heavy social life</b>: predicted grade −1.1 and a move to the Social / high-alcohol group; P(High) +1.5 points.",
                  "<b>E, mid-year G2 12 -> 7</b>: Medium -> High risk (P 0.00 -> 0.55), predicted grade 13.0 -> 7.7.",
              ])]

    # ---------------------------------------------------------------- 11 limitations
    story += [p("11. Limitations and future work", H1),
              p("11.1 Limitations", H2),
              *bullets([
                  "<b>Data</b>: small (1,044 records / 662 students), local (two Portuguese schools) and old (2005-2006); small sub-groups (e.g. Medu = 0, n = 9) are unstable.",
                  "<b>Early-warning accuracy</b>: macro-F1 ≈0.53; about half of failing students are missed at the default threshold, mostly students who look average at the start.",
                  "<b>Measurement</b>: self-reported, coarse 1-5 questionnaire scales collected once, open to social-desirability bias.",
                  "<b>Causality</b>: importance and what-if reflect associations, with confounding (socio-economic status) and selection effects (school support).",
                  "<b>Clusters</b>: weak structure (silhouette ≈0.12); boundary students are assigned somewhat arbitrarily.",
                  "<b>Identity</b>: student_id is reconstructed from 13 attributes (9 keys collide), handled conservatively by grouping.",
                  "<b>Application</b>: no authentication, persistence or drift monitoring; probabilities are not formally calibrated.",
              ]),
              p("11.2 Prioritised improvements (impact × feasibility)", H2),
              table([["#", "Improvement", "Why", "How", "How to test it works"],
                     ["1", "Cost-sensitive threshold + calibration", "default threshold catches only 54% of failing students",
                      "CalibratedClassifierCV (isotonic, grouped CV); choose the threshold minimising 5·FN + FP or maximising F2 in CV; make it the app default",
                      "Brier score and reliability diagram before/after; test High-risk recall at the chosen threshold vs 0.54, with precision"],
                     ["2", "In-year engagement signals for dropouts", "dropouts are invisible to the questionnaire",
                      "weekly attendance / LMS log-ins / submissions as rolling-window features; separate binary dropout model",
                      "recall on the G3 = 0 subgroup and weeks of advance warning on a later cohort (target recall > 0.7 at precision ≥ 0.5)"],
                     ["3", "Temporal and external validation + fairness audit", "one random split from one year overstates generalisation",
                      "train on school GP, test on MS (and vice versa) or on a later year; compare recall across sex / address",
                      "performance gap in-domain vs out-of-domain; recall gap between groups under 5 points"],
                     ["4", "Ordinal-aware models", "High &lt; Medium &lt; Low is ordered",
                      "ordinal logistic regression; or classes from quantile-boosted G3 predictions",
                      "mean absolute class error and High↔Low error rate on test; macro-F1 must not drop"],
                     ["5", "SHAP explanations", "perturbation ignores interactions",
                      "shap.TreeExplainer, one-hot columns grouped back to attributes, waterfall plots in the app",
                      "teacher study: correctness and time on 'why flagged?' questions vs current bars"],
                     ["6", "Production hardening", "public prototype",
                      "authentication, prediction logging, monthly population stability index per feature, versioned model registry, CI running pytest",
                      "alerts trigger on synthetic drift in tests; CI blocks deployment on failing tests"]],
                    [0.7, 3.2, 3.2, 5.3, 4.6], font=7.6)]

    # ---------------------------------------------------------------- 12 repro
    story += [p("12. Reproducibility and repository", H1),
              p("<i>pip install -r requirements-dev.txt</i> -> <i>python -m studentrisk.train</i> (≈4 min; writes models/, artifacts/) -> "
                "<i>python scripts/build_notebooks.py</i> (executes the 5 notebooks) -> <i>pytest</i> -> <i>streamlit run streamlit_app.py</i>. "
                "All randomness is seeded (42). Notebooks: 01 data understanding and EDA, 02 preprocessing and feature engineering, 03 modelling "
                "and evaluation, 04 clustering, insights and future work, 05 bonus verification. Notebook 03 checks that its models equal the "
                "deployed ones (identical test macro-F1)."),
              p("References", H2),
              p("P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. Proc. FUBUTEC 2008, pp. 5-12. "
                "Dataset: https://archive.ics.uci.edu/dataset/320/student+performance. Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 12, 2011.", SM)]

    doc = SimpleDocTemplate(str(ROOT / "reports" / "Project_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="Student Academic Performance & Risk Analysis",
                            author="AIE323 Project 3 team")

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1 * cm, "AIE323 Data Mining · Project 3 · Student Academic Performance & Risk Analysis")
        canvas.drawRightString(A4[0] - 2 * cm, 1 * cm, f"page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", ROOT / "reports" / "Project_Report.pdf")


if __name__ == "__main__":
    build()
