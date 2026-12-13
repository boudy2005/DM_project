from nb_helpers import SETUP, code, md

CELLS = [
md("""
# 01 · Data Understanding & Exploratory Data Analysis
**AIE323 Data Mining - Project 3: Student Academic Performance & Risk Analysis**

**Goal of the project.** Identify secondary-school students at risk of failing, predict their final grade, and discover
student behaviour groups, then deploy everything in an interactive web app.

**This notebook**: dataset description (source, attributes, types, targets) and 13 visualisations, each followed by a
written interpretation.
"""),
code(SETUP),
md("""
## 1. Dataset source

| Item | Value |
|---|---|
| Name | Student Performance (UCI Machine Learning Repository, id 320) |
| URL | https://archive.ics.uci.edu/dataset/320/student+performance |
| Authors | P. Cortez & A. Silva (2008), *Using Data Mining to Predict Secondary School Student Performance* |
| Collection | School reports + questionnaires, two Portuguese public secondary schools, school year 2005-2006 |
| Files | `student-mat.csv` (Mathematics, 395 rows), `student-por.csv` (Portuguese language, 649 rows), `;`-separated |
| License | CC BY 4.0 |

We **combine both files** (1,044 records) and add a `subject` attribute. This doubles the training data and lets one
model serve both courses, while `subject` captures the course difficulty difference.
"""),
code("""
mat = pd.read_csv(C.DATA_RAW / "student-mat.csv", sep=";")
por = pd.read_csv(C.DATA_RAW / "student-por.csv", sep=";")
print("Math:", mat.shape, " Portuguese:", por.shape)
print("Raw dtypes in the math file:", mat.dtypes.value_counts().to_dict())
print("Note: G1/G2 are stored as quoted strings in student-mat.csv ->", mat.G1.dtype)
df = load_combined()
print("Combined:", df.shape)
df.head()
"""),
md("""
## 2. Attributes, data types and targets
30 input attributes + 3 grades. `load_combined()` converts grades to integers and adds `subject`, `student_id`
(identity key, explained below), `risk_level` and `passed`.
"""),
code("""
from studentrisk.data import dataset_card
card = dataset_card(df)
card
"""),
code("""
kinds = card.kind.value_counts()
print(kinds.to_string())
print("\\nMissing values in the whole table:", int(df[C.FEATURES_MIDYEAR + ['G3']].isna().sum().sum()))
print("Exact duplicate rows:", int(df.drop(columns=['student_id']).duplicated().sum()))
"""),
md("""
**Attribute groups**

* **Demographic**: school, sex, age, address, famsize, Pstatus, guardian
* **Family / socio-economic**: Medu, Fedu, Mjob, Fjob, famrel, famsup
* **Academic**: studytime, failures, absences, schoolsup, paid, higher, traveltime, reason, nursery, G1, G2
* **Behavioural / lifestyle**: activities, internet, romantic, freetime, goout, Dalc, Walc, health

**Types.** 17 categorical attributes (8 binary yes/no, 4 binary codes, 5 nominal), 13 integer attributes that are
*ordinal* Likert-type scales (1-5 or 0-4) or counts (failures, absences, age).

**Targets.**
* `G3` - final grade 0-20 -> **regression target**.
* `risk_level` - derived from G3 -> **classification target** (thresholds justified in notebook 02):
  **High** G3 0-9 (fails), **Medium** 10-13, **Low** 14-20.
* `G1`, `G2` are first- and second-period grades. They are *inputs* only in the "mid-year" scenario because they are
  not known at the start of the year.

**Profiles that repeat.** The files carry no student identifier. The dataset authors join them on 13 demographic and
family attributes (see `student-merge.R`); we hash the same 13 values into a profile key (`student_id`). The key is a
fingerprint, not a verified identity: 662 distinct keys, 366 of them present in both files. The R join returns 382 rows
rather than 366 because some keys occur on more than one row of a file and therefore match more than once. We do not
claim to know how many real people the records describe, and we keep all rows with one key in the same split.
The same key never crosses the train/test boundary. These keys do not establish identity with certainty.
"""),
code("""
ids = df.groupby("student_id").subject.nunique()
print("distinct proxy keys:", df.student_id.nunique())
print("profile keys present in both subjects:", int((ids == 2).sum()))
per_file = df.groupby(["subject", "student_id"]).size()
print("keys on more than one row of the same file:", per_file[per_file > 1].reset_index().student_id.nunique())
files = [df[df.subject == s] for s in ("Math", "Portuguese")]
print("rows returned by the 13-column join:", len(files[0].merge(files[1], on=C.IDENTITY_COLS)))
print("ids covering >2 rows (identical identity attributes -> grouped together, conservative):",
      int((df.student_id.value_counts() > 2).sum()))
"""),
code("""
df.describe().T.round(2)
"""),
md("## 3. Exploratory visualisations"),
md("### Fig 1 - Distribution of the final grade G3 by subject"),
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(data=df, x="G3", hue="subject", bins=21, discrete=True, multiple="dodge", ax=ax[0])
ax[0].axvline(9.5, ls="--", c="k"); ax[0].text(9.7, ax[0].get_ylim()[1]*0.9, "pass mark")
ax[0].set_title("Final grade G3")
sns.boxplot(data=df, x="subject", y="G3", ax=ax[1]); ax[1].axhline(9.5, ls="--", c="k")
ax[1].set_title("G3 by subject")
save(fig, "fig01_g3_distribution"); plt.show()
print(df.groupby("subject").agg(n=("G3","size"), mean=("G3","mean"), median=("G3","median"),
      pass_rate=("passed","mean"), zeros=("G3", lambda s:(s==0).sum())).round(3))
"""),
md("""
**Interpretation.** G3 is roughly bell-shaped around 11-12 with a separate spike at **0** (53 records). Math is much
harder: mean 10.4 vs 11.9, pass rate 67% vs 85%, and 38 of the 53 zeros. Because the subject shifts the whole
distribution, `subject` is kept as a model input. The zero spike is not part of the normal grade distribution, so we
investigate it in Fig 3.
"""),
md("### Fig 2 - Risk-level class balance"),
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
order = C.RISK_LABELS
sns.countplot(data=df, x="risk_level", order=order, palette=RISK_PALETTE, ax=ax[0])
for p in ax[0].patches:
    ax[0].annotate(f"{int(p.get_height())} ({p.get_height()/len(df):.0%})", (p.get_x()+0.2, p.get_height()+5))
ax[0].set_title("Risk level (all records)")
ct = pd.crosstab(df.subject, df.risk_level, normalize="index")[order]
ct.plot.bar(stacked=True, color=[RISK_PALETTE[c] for c in order], ax=ax[1], rot=0)
ax[1].set_title("Risk mix by subject"); ax[1].legend(loc="upper right")
save(fig, "fig02_risk_balance"); plt.show()
"""),
md("""
**Interpretation.** Classes are **moderately imbalanced**: High 22%, Medium 50%, Low 28%. A model that always predicts
"Medium" gets about 50% accuracy but never finds a failing student, so we use **macro-F1** and **High-risk recall**
as the main metrics and use class weighting. The High-risk share is twice as large in Math (33%) as in Portuguese
(15%), so stratified splits must keep these proportions.
"""),
md("### Fig 3 - Who are the G3 = 0 students?"),
code("""
z = df[df.G3 == 0]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(z.G1, bins=range(0, 21), ax=ax[0]); ax[0].set_title("G1 of students with G3 = 0")
sns.histplot(z.G2, bins=range(0, 21), ax=ax[1]); ax[1].set_title("G2 of students with G3 = 0")
pd.Series({"G3 = 0": (z.absences == 0).mean(), "G3 > 0": (df[df.G3 > 0].absences == 0).mean()}).plot.bar(ax=ax[2], rot=0)
ax[2].set_title("Share with absences = 0")
save(fig, "fig03_zero_grades"); plt.show()
print(f"{len(z)} records with G3=0 | mean G1 {z.G1.mean():.1f} | G2=0: {(z.G2==0).sum()} | absences=0: {(z.absences==0).mean():.0%}")
"""),
md("""
**Interpretation.** Students with G3 = 0 had a normal first-period grade (mean G1 = 7.4) and **100% of them have zero
recorded absences**, compared with about a third of other students. Grades do not drop gradually to 0 and absences stop
being recorded, which could reflect missed assessments, although the dataset has no verified reason. They are real outcomes
(they did fail), so we **keep them** as High risk and do not treat them as errors. However, they are hard to predict from
questionnaire data, and they appear again in the error analysis.
"""),
md("### Fig 4 - Correlation matrix of numeric / ordinal attributes (Spearman)"),
code("""
num = C.NUMERIC_BASE + ["G1", "G2", "G3"]
corr = df[num].corr(method="spearman")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
ax.set_title("Spearman correlation")
save(fig, "fig04_correlation"); plt.show()
corr["G3"].drop("G3").sort_values().round(3)
"""),
md("""
**Interpretation.** Spearman is used because most attributes are ordinal. G3 is almost determined by G2 (ρ = 0.95)
and G1 (0.88), so models that use them will be very accurate but less useful for early intervention. That is why we
build two separate modes. Without grades, the strongest correlate is **failures (−0.41)**, followed by Medu (+0.24),
Fedu and studytime (+0.19), and alcohol (Dalc −0.17, Walc −0.15). Inputs are moderately inter-correlated (Dalc-Walc
0.62, Medu-Fedu 0.65, goout-Walc 0.38), which motivates the combined engineered features (`alc_weekly`, `parent_edu_max`).
No single non-grade attribute is strongly correlated with G3, so early prediction is expected to be hard.
"""),
md("### Fig 5 - Past failures vs final grade"),
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(data=df, x="failures", y="G3", ax=ax[0]); ax[0].axhline(9.5, ls="--", c="k")
ax[0].set_title("G3 by number of past failures")
pd.crosstab(df.failures, df.risk_level, normalize="index")[C.RISK_LABELS].plot.bar(
    stacked=True, color=[RISK_PALETTE[c] for c in C.RISK_LABELS], ax=ax[1], rot=0)
ax[1].set_title("Risk mix by failures")
save(fig, "fig05_failures"); plt.show()
df.groupby("failures").agg(n=("G3","size"), mean_G3=("G3","mean"), pass_rate=("passed","mean")).round(2)
"""),
md("""
**Interpretation.** Past failure is the clearest warning sign: the pass rate drops from **85%** (no failures) to **52%**
(one) and about **30%** (three or more), and mean G3 falls from 12.1 to 6.8. Only 17.5% of records have any failure, so
it is a strong but rare signal; most failing students have *no* past failure, which limits early-warning recall.
"""),
md("### Fig 6 - Study time and higher-education plans"),
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.pointplot(data=df, x="studytime", y="G3", hue="subject", ax=ax[0], dodge=0.2)
ax[0].set_xticklabels(["<2h", "2-5h", "5-10h", ">10h"]); ax[0].set_title("Mean G3 (95% CI) by weekly study time")
sns.boxplot(data=df, x="higher", y="G3", ax=ax[1]); ax[1].axhline(9.5, ls="--", c="k")
ax[1].set_title("G3 by wish to take higher education")
save(fig, "fig06_study_higher"); plt.show()
print(df.groupby("studytime").G3.mean().round(2).to_dict()); print(df.groupby("higher").agg(n=("G3","size"), mean=("G3","mean"), pass_rate=("passed","mean")).round(2))
"""),
md("""
**Interpretation.** Mean G3 rises with study time from 10.6 (<2 h) to about 12.4 (5+ h) but levels off after 5-10 h;
the confidence intervals for >10 h are wide (only 62 records). Motivation matters even more: the 89 students who do
**not** want higher education average 8.4 and only **48%** pass, against 11.6 and 81% for the others. These are
associations: motivation, study time and prior success reinforce each other.
"""),
md("### Fig 7 - Absences: skewed distribution and outliers"),
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(df.absences, bins=40, ax=ax[0]); ax[0].set_title(f"absences (skew = {df.absences.skew():.2f})")
sns.histplot(np.log1p(df.absences), bins=30, ax=ax[1]); ax[1].set_title("log(1 + absences)")
df["abs_band"] = pd.cut(df.absences, [-1, 0, 4, 10, 20, 100], labels=["0", "1-4", "5-10", "11-20", ">20"])
sns.pointplot(data=df, x="abs_band", y="passed", ax=ax[2]); ax[2].set_title("Pass rate by absence band")
save(fig, "fig07_absences"); plt.show()
q1, q3 = df.absences.quantile([.25, .75]); iqr = q3 - q1
print(f"median {df.absences.median()}, max {df.absences.max()}, IQR outliers (> {q3 + 1.5*iqr:.0f}): {(df.absences > q3 + 1.5*iqr).sum()}")
print(df.groupby("abs_band", observed=True).agg(n=("G3","size"), pass_rate=("passed","mean"), mean_G3=("G3","mean")).round(2))
df = df.drop(columns="abs_band")
"""),
md("""
**Interpretation.** Absences are heavily right-skewed (median 2, max 75, 54 IQR outliers). The outliers are plausible
(a chronically absent student), so we **keep them and apply `log1p`** instead of deleting or capping them. The
relationship is **non-monotonic**: students with 0 absences pass *less* often than those with a few, because the
zero-grade records from Fig 3 sit in the 0 band, while more than 10 absences again goes with lower pass rates. A linear model
cannot capture this U-shape, which favours tree ensembles.
"""),
md("### Fig 8 - Social life and alcohol"),
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for a, col, title in zip(ax, ["goout", "Dalc", "Walc"], ["going out", "workday alcohol", "weekend alcohol"]):
    sns.pointplot(data=df, x=col, y="G3", ax=a); a.set_title(f"Mean G3 by {title} (1 = very low, 5 = very high)")
save(fig, "fig08_social_alcohol"); plt.show()
"""),
md("""
**Interpretation.** Going out has an **inverted-U** pattern: students who go out "low" (2) do best (12.1), while
both extremes do worse (1: 10.5, 5: 10.3); very isolated students may struggle for other reasons. Alcohol
consumption shows a steadier decline: weekend alcohol 1 -> 5 goes from 11.7 to 10.4, and workday alcohol 4-5
goes with means of about 9-10. Few students report high workday drinking (52 records at 4-5), so those estimates are
noisy.
"""),
md("### Fig 9 - Family background: parental education and mother's job"),
code("""
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.pointplot(data=df, x="Medu", y="G3", ax=ax[0], label="Mother"); sns.pointplot(data=df, x="Fedu", y="G3", ax=ax[0], color="orange", label="Father")
ax[0].set_title("Mean G3 by parental education (0 none ... 4 higher)"); ax[0].legend()
order = df.groupby("Mjob").G3.mean().sort_values().index
sns.barplot(data=df, x="Mjob", y="G3", order=order, ax=ax[1]); ax[1].set_title("Mean G3 by mother's job")
save(fig, "fig09_family"); plt.show()
print(df.Medu.value_counts().sort_index().to_dict())
"""),
md("""
**Interpretation.** Children of mothers with higher education (Medu = 4) average 12.5, against 10.2 for primary-only
(Medu = 1); the father's education shows the same trend, more weakly. Mothers working in health or teaching go with
the highest grades and stay-at-home mothers with the lowest. Medu = 0 has only 9 records, so its high mean is not
reliable. Socio-economic background clearly matters, but these are fixed attributes, not intervention targets.
"""),
md("### Fig 10 - School, address and internet access"),
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for a, col in zip(ax, ["school", "address", "internet"]):
    t = df.groupby([col, "subject"]).passed.mean().unstack()
    t.plot.bar(ax=a, rot=0); a.set_ylim(0.4, 1); a.set_title(f"Pass rate by {col} and subject")
save(fig, "fig10_school_address_internet"); plt.show()
"""),
md("""
**Interpretation.** Students at Gabriel Pereira (GP) pass more often than those at Mousinho da Silveira (MS) (81% vs
69%), urban students more than rural ones (80% vs 73%), and students with home internet more than those without
(79% vs 73%). These three variables overlap (MS has more rural students), so the gaps should not be added together; the
models handle this jointly.
"""),
md("### Fig 11 - Support programmes and relationships"),
code("""
cols = ["schoolsup", "famsup", "paid", "activities", "romantic", "nursery"]
rows = []
for c in cols:
    for v, g in df.groupby(c):
        rows.append({"attribute": c, "value": v, "mean_G3": g.G3.mean(), "n": len(g)})
t = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(11, 4))
sns.barplot(data=t, x="attribute", y="mean_G3", hue="value", ax=ax); ax.set_ylim(9, 12.5)
ax.set_title("Mean G3 by yes/no attributes")
save(fig, "fig11_binary_attributes"); plt.show()
t.round(2)
"""),
md("""
**Interpretation.** Students receiving **extra school support score lower** (10.5 vs 11.5). This is **reverse
causation / selection**: the school gives support to students who already struggle. A model will therefore treat
`schoolsup = yes` as a risk *marker*, and the what-if simulator must not be read as "support lowers grades". Students
in a romantic relationship average 0.8 points less; paid classes, family support and activities show small differences.
"""),
md("### Fig 12 - From first-period to final grade"),
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(data=df, x="G1", y="G3", hue="risk_level", palette=RISK_PALETTE, alpha=0.6, ax=ax[0])
ax[0].plot([0, 20], [0, 20], "k--", lw=1); ax[0].set_title("G1 vs G3")
sns.scatterplot(data=df, x="G2", y="G3", hue="risk_level", palette=RISK_PALETTE, alpha=0.6, ax=ax[1], legend=False)
ax[1].plot([0, 20], [0, 20], "k--", lw=1); ax[1].set_title("G2 vs G3")
save(fig, "fig12_grade_progression"); plt.show()
print("Pearson r: G1-G3", round(df.G1.corr(df.G3), 3), " G2-G3", round(df.G2.corr(df.G3), 3))
"""),
md("""
**Interpretation.** Final grades follow the period grades closely (r = 0.81 for G1, 0.91 for G2) apart from the zero-grade
points at G3 = 0. Mid-year prediction is therefore much easier, but grades are only known later in the year. This
confirms the design decision of two models: an *early-warning* model without G1/G2, and a *mid-year* model that adds
them.
"""),
md("### Fig 13 - Interaction: failures × higher-education plans"),
code("""
pv = df.pivot_table(index="failures", columns="higher", values="passed", aggfunc="mean")
cnt = df.pivot_table(index="failures", columns="higher", values="passed", aggfunc="size")
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(pv, annot=cnt.astype(str) + "\\n" + (pv*100).round(0).astype(int).astype(str) + "%", fmt="", cmap="RdYlGn", vmin=0, vmax=1, ax=ax)
ax.set_title("Pass rate (and n) by failures and 'wants higher education'")
save(fig, "fig13_failures_x_higher"); plt.show()
"""),
md("""
**Interpretation.** The two strongest non-grade signals **compound**. Students with no failures who want higher
education pass about 86% of the time; with failures **and** no higher-education plans it falls to about 37%,
although that cell is small. Interactions like this are captured by tree ensembles and motivated the clustering step, which looks
for combinations of behaviours.
"""),
md("""
## 4. EDA summary
1. **No missing values or exact duplicates**, but 366 profile keys appear in both subjects, so splits must be grouped by profile key.
2. **Moderate class imbalance** (High risk 22%), so we use macro-F1, High-risk recall and class weights.
3. **G1/G2 dominate prediction**, so we build two scenarios (early warning without grades, mid-year with grades).
4. Strongest early signals: **failures, higher-education plans, parental education, study time, alcohol, school/subject**.
5. **Zero grades have no verified cause** (all have 0 recorded absences). They are kept, but they limit predictability.
6. **Absences are skewed and non-monotonic**, so we use a log transform and tree models.
7. **schoolsup is a selection effect**, which must be respected when interpreting importance and what-if results.
"""),
]
