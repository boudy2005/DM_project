from nb_helpers import SETUP, code, md

CELLS = [
md("""
# 02 · Preprocessing & Feature Engineering
Decisions about cleaning, risk thresholds, leakage prevention, encoding, scaling, new features and feature selection.
Every transformation is implemented in `studentrisk/` and used, unchanged, by training **and** the deployed app.
"""),
code(SETUP + """
from studentrisk.features import FeatureEngineer, build_preprocessor, transformed_feature_names
from studentrisk import modeling as M
df = load_combined()
"""),
md("""
## 1. Data quality checks
| Check | Finding | Decision |
|---|---|---|
| Missing values | none in any column | none needed; the pipeline still contains `SimpleImputer` (median / most frequent) as a safety net for uploaded CSVs |
| Exact duplicates | none | nothing removed |
| One profile key on several rows | 366 keys in both files; the 13-column join returns 382 pairs | **group** all splits by `student_id` (a profile fingerprint) |
| Type problems | G1/G2 quoted strings in the math file | cast to int in `load_subject()` |
| Invalid values | none (all values inside documented ranges) | ranges enforced at inference by `validation.py` |
"""),
code("""
print("missing:", int(df[C.FEATURES_MIDYEAR + ['G3']].isna().sum().sum()))
print("duplicates:", int(df.drop(columns='student_id').duplicated().sum()))
out_of_range = {c: int(((df[c] < s['min']) | (df[c] > s['max'])).sum()) for c, s in C.SCHEMA.items() if s['type'] == 'int'}
bad_cat = {c: sorted(set(df[c]) - set(s['values'])) for c, s in C.SCHEMA.items() if s['type'] == 'cat'}
print("out-of-range numeric values:", sum(out_of_range.values()), "| unexpected categories:", {k: v for k, v in bad_cat.items() if v})
"""),
md("""
## 2. Outliers
* **absences** (54 IQR outliers, max 75): plausible values, so **kept** and log-transformed (`log_absences`) for linear and
  distance-based models. Trees are unaffected by monotone transforms.
* **G3 = 0** (53 records): possible missed assessments (notebook 01, Fig 3). This is a real failing outcome, so it is
  **kept** and labelled High risk. Removing it would make the models look better and would hide the hardest cases.
* **age 20-22** (14 records): rare but valid (students who repeated years), **kept**; age is scaled.
"""),
md("""
## 3. Defensible grade categories (risk thresholds)
Portuguese secondary grades use a 0-20 scale and **10 is the pass mark**. Cortez & Silva (2008) used the Erasmus
five-level conversion: **A 16-20, B 14-15, C 12-13, D 10-11, F 0-9**. We collapse it into three actionable levels:

| Risk | G3 | Erasmus | Meaning / action |
|---|---|---|---|
| **High** | 0-9 | F | fails the year, needs intervention now |
| **Medium** | 10-13 | D, C | passes but close to the line, needs monitoring |
| **Low** | 14-20 | B, A | comfortably passes |

Why not data-driven cut points (e.g. tertiles)? They would move with each sample and subject, and they would not
match the institution's real pass/fail rule. The pass mark is the one threshold with real consequences. The
14-point cut separates "good" (B or better) from "sufficient" grades in the official scale.
"""),
code("""
fig, ax = plt.subplots(figsize=(11, 4))
sns.histplot(df.G3, bins=range(0, 22), discrete=True, ax=ax, color="#999")
for x, lab in [(9.5, "High | Medium"), (13.5, "Medium | Low")]:
    ax.axvline(x, c="k", ls="--"); ax.text(x + 0.1, ax.get_ylim()[1] * 0.9, lab)
tert = df.G3.quantile([1/3, 2/3]).values
for x in tert: ax.axvline(x, c="tab:purple", ls=":")
ax.set_title(f"G3 with chosen thresholds (dashed) vs data tertiles (dotted: {tert.round(1)})")
save(fig, "fig14_thresholds"); plt.show()
print(df.risk_level.value_counts().reindex(C.RISK_LABELS))
print("Tertiles by subject:", {s: g.G3.quantile([1/3, 2/3]).tolist() for s, g in df.groupby('subject')})
"""),
md("""
Tertile cut points differ by subject (Math vs Portuguese), so "High risk" would mean different grades in different
courses. The fixed, institution-based thresholds give the same meaning everywhere, at the cost of some imbalance
(22/50/28%), which the modelling handles with class weights and macro-averaged metrics.
"""),
md("""
## 4. Leakage prevention
1. **Hold-out test set** (20%) created once with `StratifiedGroupKFold`: stratified by risk level and **grouped by
   student**. It is used only for the final evaluation.
2. **All preprocessing inside a scikit-learn `Pipeline`** (feature engineering -> imputation -> scaling / one-hot -> model),
   so scalers, encoders and feature selectors are fitted on the training folds only during cross-validation.
3. **Grouped CV** (`StratifiedGroupKFold` / `GroupKFold`, 5 folds) for model comparison and tuning.
4. **Two scenarios for prior grades**: the no-grade model still uses recorded absences, whose timing is unknown. It is not validated for day one. G1/G2 are never used by the early-warning model; in the mid-year model they are
   legitimate inputs (known before G3) but are reported separately.
5. **Model selection on CV only**: the test set never picks a model or a hyper-parameter.

The experiment below measures what would happen with a naive (non-grouped) split.
"""),
code("""
train, test = split_train_test(df)
print(f"train {len(train)}  test {len(test)}  shared keys: {len(set(train.student_id) & set(test.student_id))}")
print(pd.concat({"train": train.risk_level.value_counts(normalize=True), "test": test.risk_level.value_counts(normalize=True)}, axis=1).round(3))
"""),
code("""
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
X, y, g = M.xy(train, "midyear", "cls")
pipe = M.make_pipeline(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1), "midyear")
naive = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro")
grouped = cross_val_score(pipe, X, y, groups=g, cv=M.cv_splitter("cls"), scoring="f1_macro")
same_student = train.groupby("student_id").subject.nunique().eq(2).sum()
print(f"shared keys in training: {same_student}")
print(f"macro-F1 naive CV   : {naive.mean():.3f} ± {naive.std():.3f}")
print(f"macro-F1 grouped CV : {grouped.mean():.3f} ± {grouped.std():.3f}")
"""),
md("""
**Interpretation.** In this run the naive and grouped estimates are practically identical (difference well inside one
standard deviation): the 299 shared keys in the training set do not make naive CV noticeably
optimistic here, because their two records have different grades and partly different answers. We still use the
grouped split. It keeps matching proxy keys together. True identities remain uncertain, and the small CV difference does not demonstrate an inflation effect.
"""),
md("""
## 5. Encoding and scaling
* **Nominal** (school, sex, address, famsize, Pstatus, Mjob, Fjob, reason, guardian, subject) and **yes/no** attributes
  -> `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`: binary columns become one 0/1 column; multi-class
  columns get one column per category (no false order).
* **Ordinal and count** attributes (Medu, Fedu, studytime, failures, Likert 1-5 scales, age, absences) keep their
  natural order as numbers and are **standardised** (`StandardScaler`). Scaling matters for Logistic Regression, SVM
  and k-NN and makes no difference to trees.
"""),
code("""
prep = build_preprocessor("early").fit(train[C.FEATURES_EARLY])
names = transformed_feature_names(prep)
print(len(C.FEATURES_EARLY), "raw inputs ->", len(names), "model features")
Xt = pd.DataFrame(prep.transform(train[C.FEATURES_EARLY]), columns=names)
Xt.iloc[:5, :12].round(2)
"""),
code("""
print("Means after scaling (≈0):", Xt[["age", "absences", "studytime"]].mean().round(3).to_dict())
print("Std after scaling (≈1):", Xt[["age", "absences", "studytime"]].std().round(3).to_dict())
print("One-hot examples:", [n for n in names if n.startswith(("Mjob", "subject", "higher"))])
"""),
md("""
## 6. Feature engineering
| Feature | Formula | Rationale |
|---|---|---|
| `alc_weekly` | (5·Dalc + 2·Walc)/7 | combines two correlated alcohol scales (ρ = 0.62) into one weekly measure |
| `parent_edu_max` | max(Medu, Fedu) | the household's highest education level |
| `support_total` | schoolsup + famsup + paid | number of support sources |
| `social_score` | goout + freetime | overall social / leisure load |
| `log_absences` | log(1 + absences) | removes the heavy right skew (skew 3.74 -> 0.17) |
| `study_social_ratio` | studytime / goout | effort relative to socialising |
| `any_failure` | failures > 0 | the jump between 0 and ≥1 failures matters most (Fig 5) |
| `grade_trend` *(mid-year)* | G2 − G1 | improving or declining during the year |
| `grade_avg` *(mid-year)* | (G1 + G2)/2 | smooths noise in single period grades |

`FeatureEngineer` is **stateless** (it learns no statistics from the data), so it cannot leak information, and it runs
inside the pipeline at inference time.
"""),
code("""
eng = FeatureEngineer().transform(df[C.FEATURES_MIDYEAR])
new = C.ENGINEERED_NUMERIC + C.ENGINEERED_BINARY + C.ENGINEERED_GRADES
corr_new = eng[new].corrwith(df.G3, method="spearman").sort_values()
fig, ax = plt.subplots(figsize=(8, 4))
corr_new.plot.barh(ax=ax, color=["#d1495b" if v < 0 else "#00798c" for v in corr_new]); ax.set_title("Spearman correlation of engineered features with G3")
save(fig, "fig15_engineered_corr"); plt.show()
print("absences skew:", round(df.absences.skew(), 2), "-> log_absences skew:", round(eng.log_absences.skew(), 2))
corr_new.round(3)
"""),
md("""
**Interpretation.** `any_failure` (about −0.4) carries nearly all the signal of `failures`, and `parent_edu_max` is
slightly stronger than Medu alone. `alc_weekly`, `study_social_ratio` and `social_score` summarise the lifestyle
block. In mid-year mode `grade_avg` is almost as informative as G2. Their value as a *set* is measured in the
ablation below.
"""),
md("""
## 7. Feature selection and reduction: comparison
We compare, with the same tuned early-warning classifier and grouped 5-fold CV (selectors fitted inside each fold):

* **No engineering** vs **all features + engineered**
* **Filter**: `SelectKBest(mutual_info_classif)` with k = 10 and 20
* **Wrapper**: recursive feature elimination (RFE) with logistic regression, 15 features
* **Embedded**: `SelectFromModel(ExtraTrees)`, keeping features above the median importance
* **Projection**: PCA keeping 95% of variance, and PCA with 10 components
"""),
code("""
import json
metrics = json.load(open(C.ARTIFACTS_DIR / "metrics.json"))
best = metrics["modes"]["early"]["best_classifier"]
params = next(r["best_params"] for r in metrics["modes"]["early"]["tuned_classifiers"] if r["model"] == best)
base_model = M.classifiers()[best].set_params(**params)
print("Base model:", best, params)
fs = M.feature_selection_experiment(train, "early", base_model)
fs.round(3)
"""),
code("""
fig, ax = plt.subplots(figsize=(10, 4.5))
d = fs.sort_values("macro_f1")
ax.barh(d.variant, d.macro_f1, xerr=d.macro_f1_std, color=["#00798c" if "engineered" in v else "#9aa5b1" for v in d.variant])
for i, (v, n) in enumerate(zip(d.macro_f1, d.n_features)): ax.text(0.405, i, f"{n} feats", va="center", color="white", fontsize=8)
ax.set_xlim(0.4, 0.62); ax.set_xlabel("CV macro-F1 (grouped 5-fold)"); ax.set_title("Feature selection / reduction comparison (early warning)")
save(fig, "fig16_feature_selection"); plt.show()
"""),
code("""
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE
from sklearn.linear_model import LogisticRegression
X, y, g = M.xy(train, "early", "cls")
Z = build_preprocessor("early").fit(X).transform(X)
names = np.array(transformed_feature_names(build_preprocessor("early").fit(X)))
mi = pd.Series(mutual_info_classif(Z, y, random_state=42), index=names).sort_values(ascending=False)
rfe = RFE(LogisticRegression(max_iter=3000, class_weight="balanced"), n_features_to_select=15, step=3).fit(Z, y)
print("Top-10 by mutual information:", mi.head(10).round(3).to_dict())
print("RFE-15 kept:", names[rfe.support_].tolist())
"""),
md("""
**Interpretation.**
* **Feature engineering helps modestly**: with the tuned Gradient Boosting model, macro-F1 goes from 0.548 (raw
  features) to **0.562** with the engineered set, and High-risk recall from 0.58 to 0.62. The gain is smaller than the
  fold standard deviation (≈0.03), so it is suggestive rather than conclusive; an earlier run with an SVM base model
  showed the same direction (0.531 -> 0.566). The engineered features are cheap and interpretable, so we keep them.
* **Selection does not help**: every filter, wrapper, embedded and PCA variant is at or below the full engineered set.
  With only about 50 features and 835 training rows, the tuned ensemble already ignores weak inputs, and dropping
  features removes small but real signals (for example parental job and reason, which MI ranks low).
* Both filter and wrapper methods agree on the core: failures / `any_failure`, `higher`, subject, school, Medu /
  `parent_edu_max`, alcohol and study time, the same signals as the EDA.
* **PCA** loses interpretability without gaining accuracy.

**Decision:** deploy the **full engineered feature set** without a selection step; the selection results are reported
as evidence. Fewer features would be preferable only if questionnaire cost mattered (Future Work).
"""),
code("""
from sklearn.decomposition import PCA
p = PCA().fit(Z)
cum = np.cumsum(p.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(range(1, len(cum) + 1), cum, marker="."); ax.axhline(0.95, ls="--", c="k")
ax.set_xlabel("components"); ax.set_ylabel("cumulative explained variance"); ax.set_title("PCA on the preprocessed early-warning features")
save(fig, "fig17_pca_variance"); plt.show()
print("components for 80% / 95% variance:", int(np.argmax(cum >= .8) + 1), int(np.argmax(cum >= .95) + 1))
"""),
md("""
**Interpretation.** Variance is spread across many components: 14 of 51 components are needed for 80% and 29 for 95% of the variance. The
attributes are not redundant, which is another reason why reduction does not improve accuracy.

## 8. Summary of preprocessing decisions
* Combined subjects + `subject` feature; grades cast to int; no imputation needed (imputer kept for robustness).
* Outliers kept; absences log-transformed; G3 = 0 kept as a real failure.
* Risk thresholds from the official pass mark and the Erasmus scale.
* Group-aware stratified split and CV; all preprocessing inside the pipeline.
* One-hot encoding for nominal attributes, standard scaling for ordinal/count attributes.
* Seven engineered features (+2 in mid-year mode); full engineered set deployed after the selection comparison.
"""),
]
