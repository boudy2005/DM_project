# 🎓 Student Academic Performance & Risk Analysis
**Student Lens**  ·  **AIE323 Data Mining – Final Project 3** (with both bonus tasks)

An end-to-end data mining application on the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance).
It **classifies each student's risk of failing** (High / Medium / Low), **predicts the final grade G3**, **discovers student
behaviour groups**, explains every prediction, and is deployed as an interactive web app with an **AI assistant** and a
**what-if simulator**.

| | |
|---|---|
| 🌐 **Live app** | [student-risk-aie323.streamlit.app](https://student-risk-aie323.streamlit.app/) |
| 💻 **Code** | [github.com/boudy2005/DM_project](https://github.com/boudy2005/DM_project) |
| 📄 **Submission report** | [Project report (PDF)](submission/Project_Report.pdf) |
| 📊 **Submission slides** | [Presentation with speaker notes (PowerPoint)](submission/Student_Lens_Presentation.pptx) |
| 📦 **Complete submission** | [Download the project, report, slides and demo (ZIP)](submission/AIE323_Topic3_Student_Lens_Final.zip) |
| 🎬 **Recorded demo** | [Download the silent walkthrough (MP4, 4:02)](submission/AIE323_Student_Lens_Demo_Final.mp4) |
| 📓 **Notebooks** | [`notebooks/`](notebooks/) (executed, with outputs) |
| 📘 **Team rehearsal** | [Individual discussion study guide](docs/TEAM_STUDY_GUIDE.md) |

> ⚠️ Risk estimates are statistical predictions from 1,044 historical records. They are **not definitive judgments**
> about any student and do not establish causes.

---

## Rehearse the demonstration

The 209-row sample built into the batch page is the held-out test set, so use it for the demonstration. Uploading the original Math or Portuguese file also works, but those rows include training records and the comparison is not a test result.

1. Open **Single student**, choose a real test record, select 7 and click **Apply pre-fill**. Predict without grades, then choose mid-year and predict again. Expect High / 10.6 and Medium / 11.9 respectively.
2. Open **Batch CSV scoring**, select mid-year and tick the 209-row sample. Check 84.2% risk accuracy and MAE 0.85. Optional G3 is for evaluation only.
3. Under **Guided scenarios**, try A and C without grades, then E with grades. Compare the outputs and explain the limits of causal interpretation.
4. Open **AI assistant** with its offline engine. Ask for overall High risk, exactly two prior failures and the best model. Expand the evidence and run the verification panel.

Use the [timed demo script](docs/DEMO_SCRIPT.md) and the [presentation with speaker notes](submission/Student_Lens_Presentation.pptx) to rehearse.

## Results at a glance

| Scenario | Classifier (test set, held-out keys) | Macro-F1 | High-risk recall | ROC-AUC | PR-AUC (High) | Grade regressor | RMSE | R² |
|---|---|---|---|---|---|---|---|---|
| Baseline | most frequent / mean | 0.222 | 0.000 | 0.500 | 0.220 | mean | 3.81 | 0.00 |
| **Early warning** (no grades) | Gradient Boosting (tuned) | **0.533** | 0.543 (0.65 at threshold 0.30) | 0.721 | 0.550 | Random Forest | 3.18 | 0.30 |
| **Mid-year** (with G1, G2) | Random Forest (tuned) | **0.842** | 0.870 | 0.960 | 0.916 | Random Forest | 1.25 | 0.89 |

**Clustering:** K-Means (k = 4) on 17 behaviour features finds *Lower alcohol use* (57%, 15% High risk), *Higher social and alcohol use*
(24%, 27%), *Receiving school support* (11%, 25%) and *No higher-ed plans* (9%, 52%).

---

## Rubric → where to find it

| Rubric item (marks) | Evidence |
|---|---|
| **Data understanding & EDA (4)** | `notebooks/01_data_understanding_eda.ipynb`: source, attribute table with types, targets, identity analysis, **13 figures, each with a written interpretation**, summary |
| **Preprocessing & feature engineering (4)** | `notebooks/02_…`: quality checks, outliers, **risk-threshold justification**, **leakage prevention** (grouped split + pipeline + naive-vs-grouped experiment), encoding/scaling, **9 engineered features**, **comparison of 8 feature selection/reduction variants** (filter, wrapper, embedded, PCA). Code: `studentrisk/features.py`, `data.py` |
| **Algorithms & implementation (6)** | `notebooks/03_…`: baseline + **6 classifiers**, baseline + **3 regressors**, two scenarios; `notebooks/04_…`: **K-Means + Ward hierarchical** clustering. Code: `studentrisk/modeling.py`, `clustering.py`, `train.py` |
| **Evaluation, tuning & interpretation (4)** | `notebooks/03_…`: grouped **GridSearchCV** for 4 models × 2 modes, multi-metric test evaluation, confusion matrices, ROC/PR, **threshold analysis**, **error analysis**, **permutation importance**, **local explanations**; `notebooks/04_…` §5: **8 evidence-based insights** |
| **Deployment (6)** | `streamlit_app.py` + `app_pages/`: manual entry, **CSV batch scoring**, real models, interactive charts, explanations, **input validation**, ethics disclaimer. Tests: `tests/test_app.py` |
| **Limitations & future work (2)** | `notebooks/04_…` §6, report §9 and slide 15. The report ranks six proposals and gives a rationale, implementation plan and evaluation metric for each of the first three |
| **Report, repo & docs (1)** | this README, `requirements.txt`, `.env.example`, `reports/Project_Report.pdf`, `docs/` |
| **Individual understanding (3)** | `docs/TEAM_STUDY_GUIDE.md` (likely questions with answers), `docs/DEMO_SCRIPT.md` (3-5 min video) |
| **Bonus 1: AI assistant (1.5)** | `studentrisk/assistant.py`, page *AI assistant*; **verified 21/21 facts across 9 questions** (`notebooks/05_…`, *Verify* tab, `tests/test_bonus.py`) |
| **Bonus 2: What-if (1.5)** | `studentrisk/service.py` (`what_if`, `sweep`, `population_what_if`), page *What-if simulator*; **5 scenarios explained** in `notebooks/05_…` |
| **Bonus integration & testing (2)** | both features live in the deployed app; 85 automated tests. See report p. 10 |

---

## Repository structure

```
├── streamlit_app.py            # web app entry point (multi-page navigation)
├── app_pages/                  # Home, Explore, Single student, Batch CSV, Groups, Performance, What-if, Assistant
├── studentrisk/                # the data mining package (used by notebooks, training, app, tests)
│   ├── config.py               # paths, column groups, risk thresholds, input schema, disclaimer
│   ├── data.py                 # load + combine subjects, student_id, risk labels, grouped split
│   ├── features.py             # FeatureEngineer + preprocessing pipeline (encoding, scaling)
│   ├── modeling.py             # model zoo, grouped CV, GridSearch, evaluation, feature selection study
│   ├── clustering.py           # behaviour clustering, k selection, profiles, naming
│   ├── explain.py              # permutation importance + local perturbation explanations
│   ├── validation.py           # schema validation for manual input and CSV uploads
│   ├── service.py              # loads artifacts once; predict / explain / what-if
│   ├── assistant.py            # Bonus 1: grounded tools + deterministic engine + Claude tool-use engine
│   ├── assistant_checks.py     # assistant answers vs independently computed ground truth
│   └── train.py                # end-to-end training -> models/ + artifacts/
├── notebooks/                  # 01 EDA · 02 preprocessing/FE · 03 models/evaluation · 04 clustering/insights/future work · 05 bonus
├── data/raw/                   # original UCI files (CC BY 4.0)
├── data/processed/             # combined data with split, cluster and PCA columns
├── models/                     # trained pipelines (joblib)
├── artifacts/                  # metrics.json, CV tables, importances, cluster profiles, test predictions
├── reports/                    # Project_Report.pdf, Project_Presentation.pptx, figures/
├── scripts/                    # notebook / report builders
├── tests/                      # pytest suite (85 tests)
└── docs/                       # team study guide, demo script, deployment guide, project info
```

## Setup and running locally

Requires **Python 3.12**. On Windows, double-click `Run_Demo.cmd` to use the prepared environment or set up a local one on first launch. The first installation needs internet access.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt       # requirements.txt alone is enough to run the app

streamlit run streamlit_app.py            # open http://localhost:8501
```

The trained models are committed, so the app runs straight away. To reproduce everything from the raw data:

```bash
python -m studentrisk.train               # ~4 min: CV, tuning, evaluation, clustering -> models/, artifacts/
python scripts/build_notebooks.py         # re-executes the 5 notebooks (and regenerates reports/figures)
python scripts/build_report.py            # rebuilds reports/Project_Report.pdf (needs Microsoft Edge or Google Chrome)
# the slides in reports/ were designed in Canva and exported; they are not generated by a script
pytest                                    # 85 tests
```

### Optional: Claude for the AI assistant
The assistant works **without any API key**: a deterministic, grounded engine answers from the project tools. To let
Claude interpret the questions (it still answers only through the same tools), copy `.env.example` to `.env` and set
`ANTHROPIC_API_KEY`, or add it to Streamlit Cloud *Secrets*. If the API fails, the app falls back automatically.

## Deployment
Streamlit Community Cloud (free):
1. Push this repository to GitHub (public).
2. Go to <https://share.streamlit.io> → **Create app** → select the repo, branch `main`, main file **`streamlit_app.py`**,
   and in *Advanced settings* choose **Python 3.12**.
3. Optional: in *Advanced settings → Secrets* add `ANTHROPIC_API_KEY = "…"`.
4. Deploy, then put the URL in this README and in `docs/project_info.json`, and rebuild the report and slides.

Details and troubleshooting: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Method summary
* **Data:** both subjects combined (1,044 rows) + `subject`; no missing values or duplicates; all 53 zero final grades retained as observed failures, with cause unknown.
* **Risk levels:** High = G3 0-9 (official fail), Medium = 10-13, Low = 14-20 (Erasmus F | D-C | B-A).
* **Identity:** the data has no student identifier. `student_id` is a profile fingerprint built from 13 demographic and family answers: 662 distinct keys, 366 present in both files. The authors' 13-column join returns 382 rows because 11 keys repeat within a file. Different people can share a key, so the number of real students is unknown.
* **Leakage prevention:** stratified **grouped** hold-out by that key; all preprocessing in a Pipeline; grouped CV; the test set is never used for selection; G1/G2 excluded from the early-warning model. Recorded absences have no timestamp, so first-day performance remains unknown.
* **Models:** baseline, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, k-NN (class weights where supported); Ridge / RF / GB regressors; K-Means vs Ward.
* **Explainability:** permutation importance (global) + perturbation-based local explanations in the app.

## Data source & license
Cortez, P. & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* UCI Machine Learning
Repository, CC BY 4.0.
