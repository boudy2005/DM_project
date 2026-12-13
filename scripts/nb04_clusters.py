from nb_helpers import SETUP, code, md

CELLS = [
md("""
# 04 · Clustering Student Behaviour Groups, Insights, Limitations & Future Work
Unsupervised discovery of **behaviour groups**: how students study, attend, socialise and get support. **Grades are not
used for clustering**; they are only used afterwards to describe how the groups perform.
"""),
code(SETUP + """
import json
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram
from studentrisk.clustering import (cluster_preprocessor, k_selection, fit_kmeans, cluster_profiles, name_clusters,
                                    pca_2d, READABLE, YESNO_IN_CLUSTER)
df = load_combined()
print(len(C.CLUSTER_FEATURES), "behaviour features:", C.CLUSTER_FEATURES)
"""),
md("""
## 1. Feature preparation for clustering
* 17 behaviour attributes (study time, failures, absences, going out, free time, alcohol, family relations, health,
  travel time, activities, romantic, higher, school/family support, paid classes, internet).
* Demographics are excluded on purpose: groups should be actionable behaviours, not sex/age/school.
* yes/no -> 0/1; **absences -> log1p** (otherwise a few values of 30-75 dominate Euclidean distance); then all features
  are **standardised** so each has equal weight.
"""),
md("## 2. Choosing k: elbow, silhouette, Davies-Bouldin, Calinski-Harabasz and agreement with hierarchical clustering"),
code("""
ks = k_selection(df, range(2, 11))
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
ax[0].plot(ks.k, ks.inertia, marker="o"); ax[0].set_title("Elbow: K-Means inertia")
ax[1].plot(ks.k, ks.kmeans_silhouette, marker="o", label="K-Means"); ax[1].plot(ks.k, ks.agglo_silhouette, marker="s", label="Ward")
ax[1].set_title("Silhouette (higher = better)"); ax[1].legend()
ax[2].plot(ks.k, ks.kmeans_davies_bouldin, marker="o", label="Davies-Bouldin (lower = better)")
ax2 = ax[2].twinx(); ax2.plot(ks.k, ks.agreement_ARI, marker="^", c="tab:green", label="ARI K-Means vs Ward")
ax[2].set_title("Davies-Bouldin & stability"); ax[2].legend(loc="upper left"); ax2.legend(loc="upper right")
save(fig, "fig25_k_selection"); plt.show()
ks.round(3)
"""),
md("""
**Interpretation.** The elbow curve has no sharp bend, and silhouettes are low (0.07-0.12), so student behaviour forms
a **continuum** rather than sharply separated types. Within that limit **k = 4** is the best choice: it has the highest
K-Means silhouette of all k (0.124, just above k = 2), Ward scores the same there (although Ward on its own is higher at k = 2), Davies-Bouldin is clearly
lower than for k = 2-3, and the K-Means partition agrees strongly with an independent hierarchical method (ARI 0.675),
so the groups are not an artefact of one algorithm. k = 2 only separates one broad split in study behaviour, which is too
coarse to act on.
"""),
md("## 3. Final K-Means (k = 4) and comparison with Agglomerative (Ward) clustering"),
code("""
K = 4
km = fit_kmeans(df, K)
labels = km.predict(df[C.CLUSTER_FEATURES])
Z = km.named_steps["prep"].transform(df[C.CLUSTER_FEATURES])
ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(Z)
print(f"silhouette K-Means {silhouette_score(Z, labels):.3f} | Ward {silhouette_score(Z, ward.labels_):.3f} | ARI {adjusted_rand_score(labels, ward.labels_):.3f}")
print(pd.crosstab(labels, ward.labels_, rownames=["K-Means"], colnames=["Ward"]))
"""),
code("""
fig, ax = plt.subplots(figsize=(13, 4))
sample = np.random.RandomState(0).choice(len(Z), 250, replace=False)
dendrogram(linkage(Z[sample], method="ward"), no_labels=True, color_threshold=None, ax=ax)
ax.set_title("Ward dendrogram (250-record sample)"); save(fig, "fig26_dendrogram"); plt.show()
"""),
md("## 4. Cluster profiles and naming"),
code("""
prof = cluster_profiles(df, labels)
names, desc = name_clusters(prof, df)
prof.insert(0, "name", [names[i] for i in prof.index]); prof.insert(1, "description", [desc[i] for i in prof.index])
prof[["name", "description", "size", "share", "mean_G3", "pass_rate", "high_risk_rate"]].round(3)
"""),
code("""
base = df[C.CLUSTER_FEATURES].copy()
for c in YESNO_IN_CLUSTER: base[c] = (base[c] == "yes").astype(int)
z = (prof[C.CLUSTER_FEATURES] - base.mean()) / base.std()
z.index = prof.name
fig, ax = plt.subplots(figsize=(15, 3.8))
sns.heatmap(z.rename(columns=READABLE), annot=True, fmt=".1f", cmap="RdBu_r", center=0, vmin=-2, vmax=2, ax=ax)
ax.set_title("Cluster centroids in standard deviations from the overall mean"); save(fig, "fig27_cluster_heatmap"); plt.show()
"""),
code("""
coords, pca = pca_2d(km, df)
d = df.assign(cluster=[names[i] for i in labels], pc1=coords[:, 0], pc2=coords[:, 1])
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
sns.scatterplot(data=d, x="pc1", y="pc2", hue="cluster", alpha=.6, s=20, ax=ax[0])
ax[0].set_title(f"Clusters in PCA space ({pca.explained_variance_ratio_.sum():.0%} of variance shown)")
mix = pd.crosstab(d.cluster, d.risk_level, normalize="index")[C.RISK_LABELS]
mix.plot.barh(stacked=True, color=[C.RISK_COLORS[c] for c in C.RISK_LABELS], ax=ax[1]); ax[1].set_title("Risk mix per cluster")
save(fig, "fig28_clusters_pca_risk"); plt.show()
"""),
md("""
**Interpretation of the groups** (sizes and rates from the table above):

| Group | Behaviour profile | Outcome |
|---|---|---|
| **Lower alcohol use** (≈57%) | lowest alcohol, average study time, few failures, all want higher education, no school support | best results: mean G3 ≈12.2, High risk ≈15% |
| **Higher social and alcohol use** (≈24%) | much more going out and drinking (weekend and workday), more absences, less study | mean G3 ≈10.7, High risk ≈27% |
| **Receiving school support** (≈11%) | all receive extra school support, low alcohol, study above average | mean G3 ≈10.5, High risk ≈25%: support is given *because* they struggle |
| **No higher-ed plans** (≈9%) | none want higher education, many past failures, least study time | worst: mean G3 ≈8.4, High risk ≈52%, pass rate below 50% |

The groups were found **without grades**, yet their outcomes differ strongly (High-risk rate from 15% to 52%), so the
behaviour patterns are meaningful for academic risk. The app assigns every new student to one of these groups with
the saved K-Means pipeline.
"""),
md("""
## 5. Evidence-based, actionable insights
Each insight cites the analysis that supports it.

1. **Past failures are the strongest early-warning signal.** Pass rate 85% with no failures vs 52% after one and ≈30%
   after three (NB01 Fig 5); the top permutation-importance feature of the early model (NB03 §4.3).
   **Action:** offer voluntary check-ins to students with prior failures and evaluate take-up.
2. **Lack of higher-education plans marks a high-risk minority.** The 89 students not aiming for higher education pass
   only 48% of the time, and they form the "No higher-ed plans" cluster with 52% High risk (NB01 Fig 6, NB04 §4).
   **Action:** career guidance and mentoring aimed at this group, which is small enough (≈9%) to target individually.
3. **Reassess once both period grades are available.** Adding G1/G2 raises macro-F1 from ≈0.53 to ≈0.84 and
   High-risk recall from ≈0.54 to ≈0.87 (NB03 §5); a drop in G2 sharply raises the predicted risk (what-if scenario E).
   **Action:** re-score all students with the mid-year model when both grades are published.
4. **A lack of previous failures does not guarantee a pass.** 95% of the failing students the early model misses have
   no past failure, and the 53 G3 = 0 records (all with zero recorded absences, unknown reason) produce the
   largest regression errors (NB01 Fig 3, NB03 §4.2, §6).
   **Action:** add attendance and engagement tracking during the year (sudden stop in attendance or submissions) as
   a separate prompt for staff to check in.
5. **Higher social and alcohol use marks a sizeable at-risk group.** Almost a quarter of records fall in the
   "Higher social and alcohol use" group with 27% High risk vs 15% for the "Lower alcohol use" group; mean G3 falls from 11.7 to 10.4
   as weekend alcohol rises (NB01 Fig 8, NB04 §4). **Action:** health and well-being programmes and parent
   communication, evaluated by comparing this cluster's pass rate before and after.
6. **Mathematics needs more support than Portuguese.** Math has twice the High-risk share (33% vs 15%) and 38 of the
   53 zero grades (NB01 Fig 1-2). **Action:** put extra tutoring capacity into Math, especially at the MS school
   (Math pass rate 63%).
7. **Flagging threshold is a policy choice.** Lowering the High-risk flag threshold from the default to P ≥ 0.30 raises
   recall on failing students from 54% to 65% (and to 87% at 0.20) at the cost of more false alarms (NB03 §4.1). **Action:** compare the extra 13 false alarms at 0.30 with the five additional failures caught and validate capacity before changing the default.
8. **School support is a marker, not a cause.** Supported students score lower (10.5 vs 11.5) and may already be struggling before receiving help (NB01 Fig 11). **Action:** evaluate support programmes with before/after or matched
   comparisons, never with raw correlations.
"""),
md("""
## 6. Limitations and Future Work

### 6.1 Limitations
1. **Small, old, local dataset.** 1,044 records (662 reconstructed keys) from two Portuguese schools in 2005-2006. Results may not
   transfer to other countries, school systems or the post-smartphone era; small sub-groups (e.g. Medu = 0, n = 9) give
   unstable estimates.
2. **Limited early-warning accuracy.** Without grades, macro-F1 is ≈0.53 and about half of failing students are missed
   at the default threshold, including 20 records with no previous failures. Absence totals lack a cutoff date.
3. **Self-reported, ordinal questionnaire data.** Alcohol, study time and free time are coarse 1-5 self-reports, open to
   social-desirability bias, and they are measured once.
4. **Associational models.** Importance and what-if results reflect correlations; confounders (socio-economic status) and
   selection effects (school support) mean they must not be read causally.
5. **Weak cluster structure.** Silhouette ≈0.12: the groups summarise a continuum, and individual students near
   boundaries may be assigned somewhat arbitrarily.
6. **Identity key.** `student_id` is reconstructed from 13 attributes; 9 keys have more than two records, which we
   handle conservatively by grouping, but true student identity is unknown.
7. **Deployment.** The app has no authentication, no data persistence, and no monitoring for data drift; probabilities
   are not formally calibrated.

### 6.2 Prioritised improvements (impact × feasibility)

| # | Improvement | Why | How (technical plan) | How to test it works | Impact / feasibility |
|---|---|---|---|---|---|
| 1 | **Time-limited engagement signals** | attendance timing is unknown and zero grades have no documented cause | add weekly attendance, LMS log-ins and assignment submissions as time-series features (rolling 2-4 week counts, trend slope); compare week-four signals against a model with all absence features removed | High-risk recall on the G3 = 0 subgroup, and time-to-detection (weeks before the exam) on a temporally later cohort; target recall > 0.7 at precision ≥ 0.5 | **High / medium** (needs school data access) |
| 2 | **Cost-sensitive threshold + probability calibration** | the default argmax threshold catches only 54% of failing students; probabilities feed decisions | fit `CalibratedClassifierCV` (isotonic, grouped CV) on the training folds; choose the High-risk threshold that maximises F2 or minimises 5·FN + 1·FP via CV; validate against a fresh cohort before deployment | Brier score and reliability diagram before vs after calibration; test-set High-risk recall at the chosen threshold vs the current 0.54, with precision reported | **High / high** (a few lines with scikit-learn) |
| 3 | **Ordinal-aware modelling** | High < Medium < Low is ordered; current classifiers ignore that order | (a) ordinal logistic regression (`mord` / `statsmodels OrderedModel`); (b) derive classes from the calibrated G3 regressor's predictive distribution (quantile gradient boosting) | mean absolute class error and the rate of "two-step" mistakes (High↔Low) on the test set; macro-F1 must not drop | Medium / high |
| 4 | **Temporal + external validation** | a single random split from one year overstates generalisation | collect a later cohort (or the other school as a hold-out domain); train on school GP, test on MS and vice versa | performance drop between in-domain CV and the out-of-domain test; also run a per-subgroup fairness audit (sex, address) of recall gaps | High / medium |
| 5 | **Richer explanations with SHAP** | perturbation explanations ignore feature interactions | add `shap.TreeExplainer` for the tree ensembles, show waterfall plots in the app, and group one-hot columns back to their attribute | user study with 5-10 teachers: correctness on "why is this student flagged?" questions and time-to-answer vs the current bars | Medium / high |
| 6 | **Production hardening** | public prototype with no monitoring | authentication (Streamlit auth / OAuth), track aggregate feature distributions without identifiable records, compute the population stability index per feature monthly, add a model registry with versioned artifacts and CI running `pytest` | alerts fire on synthetic drifted data in tests; CI blocks a deployment when any test fails | Medium / medium |

**Priority order:** 2 (validate calibration) -> 1 (attendance timing) -> 4 (credibility) -> 3 -> 5 -> 6.
"""),
]
