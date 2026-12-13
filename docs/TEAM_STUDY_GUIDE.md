# Team study guide: individual discussion (3 marks)

Every member must be able to explain **the whole project**. Read this file, run the app once, and skim notebooks 01-05.

## Rehearsal order

Everyone should be ready to run the whole demo and answer questions about every stage. Use the speaker notes in the presentation to practise. These are rehearsal topics, not claims about who did the work.

| Slides | Focus | Evidence |
|---|---|---|
| 1–3 | Risk thresholds, sample and trends | Notebook 01 |
| 4–5 | Grouped split and preprocessing | Notebook 02 |
| 6–9 | Selection, errors and cutoff trade-off | Notebook 03 |
| 10 | Clusters and uncertainty | Notebook 04 |
| 11–13 | Live application and both bonuses | Notebook 05 and DEMO_SCRIPT.md |
| 14–16 | Actions, limits and priorities | Report sections 8 and 9 |

## Key numbers to remember
* 1,044 records = 395 Math + 649 Portuguese; 662 reconstructed profile keys (not verified student IDs), 366 of them in both files. The 13-field join returns 382 rows because 11 keys repeat within a file.
* Risk: High (G3 0-9) 22% · Medium (10-13) 50% · Low (14-20) 28%.
* Train 835 / test 209, grouped by profile key, stratified by risk.
* Early warning: Gradient Boosting, test macro-F1 **0.533** (baseline 0.222), High-risk recall 0.54 (0.65 at threshold 0.30), ROC-AUC 0.72, PR-AUC 0.550 (random 0.220).
* Mid-year: Random Forest, macro-F1 **0.842**, High-risk recall 0.87, ROC-AUC 0.96, PR-AUC 0.916.
* Regression: RMSE 3.18 early / **1.25** mid-year (baseline 3.81), R² 0.30 / 0.89.
* Clusters: k = 4, silhouette 0.124, ARI vs Ward 0.68; High-risk rates 15% (Lower alcohol use) / 25% (Receiving school support) / 27% (Higher social and alcohol use) / 52% (No higher-ed plans).
* Assistant: 21 / 21 facts verified across 9 questions. Tests: 85 passing.

## Likely questions and model answers

**Data & EDA**
- *Why combine the two files?* More data (1,044 rows) and one model for both subjects; `subject` captures the difficulty difference (Math pass rate 67% vs 85%).
- *What is the target?* G3 for regression; `risk_level` derived from G3 for classification.
- *What did you find about G3 = 0?* 53 records, all with 0 recorded absences and no documented reason. The zero grades count as failures.
- *Strongest predictors?* With grades: G2 (ρ = 0.95), G1. Without grades: failures (−0.41), higher, Medu, studytime, alcohol.

**Preprocessing**
- *How did you choose the thresholds?* The official pass mark 10/20 and the Erasmus scale the dataset authors used (F 0-9, D-C 10-13, B-A 14-20). Tertiles were rejected because they differ by subject and ignore the real rule.
- *How did you prevent leakage?* (1) Grouped, stratified hold-out by profile key (`student_id`); (2) all preprocessing inside a Pipeline, fitted on training folds; (3) grouped CV; (4) the test set never used for selection; (5) G1/G2 kept out of the early-warning model.
- *Did grouping change the CV score?* Not noticeably (0.838 naive vs 0.843 grouped). We report this honestly and keep grouping because the same proxy key cannot cross the split. True identities remain uncertain.
- *Encoding and scaling?* One-hot for nominal and yes/no (`drop="if_binary"`, `handle_unknown="ignore"`); ordinal and count attributes are standardised (needed by LR, SVM and k-NN; irrelevant for trees).
- *Outliers?* Absences: kept, log1p (skew 3.74 → 0.17). G3 = 0: kept. Age 20-22: kept.
- *Feature engineering?* alc_weekly, parent_edu_max, support_total, social_score, log_absences, study_social_ratio, any_failure (+ grade_trend, grade_avg mid-year). Modest gain: 0.548 → 0.562 macro-F1.
- *Feature selection?* Compared SelectKBest-MI (k = 10, 20), RFE, ExtraTrees SelectFromModel and PCA (95%, 10 components); none beat the full engineered set, so no selector is deployed.

**Models & evaluation**
- *Why these algorithms?* Different families: linear (LR), single tree, bagging (RF), boosting (HistGB), kernel (SVM), instance-based (k-NN), plus a Dummy baseline.
- *Why macro-F1 and not accuracy?* Imbalance: predicting "Medium" always gives 50% accuracy and 0 recall on High risk.
- *Why not SMOTE?* Interpolating ordinal 1-5 answers produces unrealistic values; class weights achieve rebalancing without synthetic data.
- *How was the final model chosen?* On CV only: models within 0.01 macro-F1 are tied (about half the fold std), and ties are broken by High-risk recall.
- *Why is early-warning accuracy low?* The questionnaire describes background and habits; 95% of missed failing students had no prior failure and most failed narrowly. Absence totals have no date. Test again without them before claiming day-one performance.
- *What is permutation importance?* The drop in test macro-F1 when one feature's values are shuffled; it is model-agnostic. Correlated features share credit.
- *How do the local explanations work?* Each input is reset to a typical training value (median or mode) and the change in P(High) or predicted grade is measured.
- *Why does school support look harmful?* Students who already struggle may receive extra support. We cannot infer its causal effect.

**Clustering**
- *Which features?* 17 behaviour features (no grades, no demographics); absences log-transformed; all standardised.
- *Why k = 4?* The highest K-Means silhouette of all k tested, Ward's silhouette ties, ARI 0.675 with Ward (agreement does not demonstrate stability), and it gives actionable groups. k = 2 gives only one broad split. Group names describe observed answers at one point in time; they are not traits of a person.
- *The silhouette is low. Is that a problem?* Behaviour is a continuum. We present the groups as summaries and validated them with a second algorithm and by their very different outcomes (15% → 52% High risk).

**Identity and evaluation**
- *How many students are there?* Unknown. There are 1,044 subject records and 662 distinct profile keys, and different people can share a key.
- *What is PR-AUC (average precision) and why report it?* It summarises precision across all recall levels for the High-risk class. A random ranking scores the share of High records, 0.220; the models score 0.550 without grades and 0.916 with them.
- *Is the batch page's accuracy a test result?* Only for the built-in 209 held-out records. A comparison on any other file may include rows the models trained on.

**Deployment**
- *How is inference preprocessing the same as training?* The whole Pipeline (feature engineering, encoding, scaling, model) is saved with joblib, and a test proves the deployed models reproduce the training test metrics exactly.
- *Input validation?* A schema in `config.SCHEMA`: allowed categories, integer ranges, required columns. Invalid rows are skipped and reported; yes/no case and subject aliases are normalised.
- *Is anything hard-coded?* No: dashboards read `metrics.json`, CSV artifacts and live model predictions.

**Bonus**
- *How do you stop the assistant from hallucinating?* Answers come only from tool results computed from the data and models. Claude's system prompt forbids numbers that do not come from tools. Out-of-scope questions get no answer. Every answer shows its evidence, and 21 facts are checked automatically against pandas.
- *Does it need an API key?* No. The grounded engine works offline; Claude is optional and falls back on errors.
- *What do the what-if scenarios show?* History dominates the early model (scenario A); absences alone change little (B); support shows the selection effect (C); a social-life change moves the student to a different cluster (D); a G2 drop flips the student to High risk (E). None of these are causal claims.

**Limitations & future work**: be ready to name three limitations and explain the top three improvements in priority order. For each, explain why it matters, how to implement it and which metric would show an improvement ([report](../submission/Project_Report.pdf), section 9).
