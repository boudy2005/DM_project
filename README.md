# 🎓 Student Academic Performance & Risk Analysis
**AIE323 Data Mining – Final Project 3** (with both bonus tasks)

An end-to-end data mining application on the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance).
It **classifies each student's risk of failing** (High / Medium / Low), **predicts the final grade G3**, **discovers student
behaviour groups**, explains every prediction, and is deployed as an interactive web app with an **AI assistant** and a
**what-if simulator**.

| | |
|---|---|
| 🌐 **Live app** | [student-risk-aie323.streamlit.app](https://student-risk-aie323.streamlit.app/) |
| 💻 **Code** | [github.com/boudy2005/DM_project](https://github.com/boudy2005/DM_project) |
| 📄 **Report** | [`reports/Project_Report.pdf`](reports/Project_Report.pdf) |
| 📊 **Slides** | [`reports/Project_Presentation.pptx`](reports/Project_Presentation.pptx) |
| 📓 **Notebooks** | [`notebooks/`](notebooks/) (executed, with outputs) |

> ⚠️ Risk estimates are statistical predictions from 1,044 historical records. They are **not definitive judgments**
> about any student and do not establish causes.

---

## Results at a glance

| Scenario | Classifier (test set, unseen students) | Macro-F1 | High-risk recall | ROC-AUC | Grade regressor | RMSE | R² |
|---|---|---|---|---|---|---|---|
| Baseline | most frequent / mean | 0.222 | 0.000 | 0.500 | mean | 3.81 | 0.00 |
| **Early warning** (no grades) | Gradient Boosting (tuned) | **0.533** | 0.543 (0.65 at threshold 0.30) | 0.721 | Random Forest | 3.18 | 0.30 |
| **Mid-year** (with G1, G2) | Random Forest (tuned) | **0.842** | 0.870 | 0.960 | Random Forest | 1.25 | 0.89 |

**Clustering:** K-Means (k = 4) on 17 behaviour features finds *Focused mainstream* (57%, 15% High risk), *Social / high-alcohol*
(24%, 27%), *School-supported learners* (11%, 25%) and *Disengaged* (9%, 52%).

---

## Rubric → where to find it

| Rubric item (marks) | Evidence |
|---|---|
| **Data understanding & EDA (4)** | `notebooks/01_data_understanding_eda.ipynb`: source, attribute table with types, targets, identity analysis, **13 figures, each with a written interpretation**, summary |
| **Preprocessing & feature engineering (4)** | `notebooks/02_…`: quality checks, outliers, **risk-threshold justification**, **leakage prevention** (grouped split + pipeline + naive-vs-grouped experiment), encoding/scaling, **9 engineered features**, **comparison of 8 feature selection/reduction variants** (filter, wrapper, embedded, PCA). Code: `studentrisk/features.py`, `data.py` |
| **Algorithms & implementation (6)** | `notebooks/03_…`: baseline + **6 classifiers**, baseline + **3 regressors**, two scenarios; `notebooks/04_…`: **K-Means + Ward hierarchical** clustering. Code: `studentrisk/modeling.py`, `clustering.py`, `train.py` |
| **Evaluation, tuning & interpretation (4)** | `notebooks/03_…`: grouped **GridSearchCV** for 4 models × 2 modes, multi-metric test evaluation, confusion matrices, ROC/PR, **threshold analysis**, **error analysis**, **permutation importance**, **local explanations**; `notebooks/04_…` §5: **8 evidence-based insights** |
| **Deployment (6)** | `streamlit_app.py` + `app_pages/`: manual entry, **CSV batch scoring**, real models, interactive charts, explanations, **input validation**, ethics disclaimer. Tests: `tests/test_app.py` |
| **Limitations & future work (2)** | `notebooks/04_…` §6, report §11, slides 17-18: 7 limitations, **6 prioritised improvements**, each with why / how / test metric |
| **Report, repo & docs (1)** | this README, `requirements.txt`, `.env.example`, `reports/Project_Report.pdf`, `docs/` |
| **Individual understanding (3)** | `docs/TEAM_STUDY_GUIDE.md` (likely questions with answers), `docs/DEMO_SCRIPT.md` (3-5 min video) |
| **Bonus 1: AI assistant (1.5)** | `studentrisk/assistant.py`, page *AI assistant*; **verified 19/19 facts across 8 questions** (`notebooks/05_…`, *Verify* tab, `tests/test_bonus.py`) |
| **Bonus 2: What-if (1.5)** | `studentrisk/service.py` (`what_if`, `sweep`, `population_what_if`), page *What-if simulator*; **5 scenarios explained** in `notebooks/05_…` |
| **Bonus integration & testing (2)** | both features live in the deployed app; 37 automated tests; report §10 |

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
├── scripts/                    # notebook / report / slide builders
├── tests/                      # pytest suite (37 tests)
└── docs/                       # team study guide, demo script, deployment guide, project info
```

## Setup and running locally

Requires **Python 3.12**.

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
python scripts/build_report.py            # rebuilds reports/Project_Report.pdf
python scripts/build_slides.py            # rebuilds reports/Project_Presentation.pptx
pytest                                    # 37 tests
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
* **Data:** both subjects combined (1,044 rows) + `subject`; no missing values or duplicates; G3 = 0 kept as genuine failures (probable dropouts).
* **Risk levels:** High = G3 0-9 (official fail), Medium = 10-13, Low = 14-20 (Erasmus F | D-C | B-A).
* **Leakage prevention:** stratified **grouped** hold-out by reconstructed student identity; all preprocessing in a Pipeline; grouped CV; the test set is never used for selection; G1/G2 excluded from the early-warning model.
* **Models:** baseline, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, k-NN (class-weighted); Ridge / RF / GB regressors; K-Means vs Ward.
* **Explainability:** permutation importance (global) + perturbation-based local explanations in the app.

## Data source & license
Cortez, P. & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* UCI Machine Learning
Repository, CC BY 4.0.
