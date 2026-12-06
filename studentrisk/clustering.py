"""Unsupervised discovery of student behaviour groups."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config as C

YESNO_IN_CLUSTER = [c for c in C.CLUSTER_FEATURES if c in C.BINARY_YESNO]
NUM_IN_CLUSTER = [c for c in C.CLUSTER_FEATURES if c not in C.BINARY_YESNO]

READABLE = {
    "studytime": "study time", "failures": "past failures", "absences": "absences",
    "goout": "going out", "freetime": "free time", "Dalc": "workday alcohol",
    "Walc": "weekend alcohol", "famrel": "family relations", "health": "health",
    "traveltime": "travel time", "activities": "extra-curricular activities",
    "romantic": "romantic relationship", "higher": "higher-education plans",
    "schoolsup": "school support", "famsup": "family support",
    "paid": "paid classes", "internet": "home internet",
}


def _yesno_to_int(X):
    X = pd.DataFrame(X, columns=YESNO_IN_CLUSTER)
    return (X.astype(str).apply(lambda s: s.str.lower()) == "yes").astype(int).to_numpy()


def _log1p(X):
    return np.log1p(np.asarray(X, dtype=float))


def cluster_preprocessor() -> ColumnTransformer:
    """Scale behaviour features; absences are log-transformed first because a
    few extreme values (up to 75) would otherwise dominate Euclidean distance."""
    num_other = [c for c in NUM_IN_CLUSTER if c != "absences"]
    return ColumnTransformer([
        ("abs", Pipeline([("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), ["absences"]),
        ("num", StandardScaler(), num_other),
        ("bin", Pipeline([("yn", FunctionTransformer(_yesno_to_int, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), YESNO_IN_CLUSTER),
    ], verbose_feature_names_out=False)


def k_selection(df: pd.DataFrame, k_range=range(2, 11)) -> pd.DataFrame:
    Z = cluster_preprocessor().fit_transform(df[C.CLUSTER_FEATURES])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=C.RANDOM_STATE).fit(Z)
        ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "kmeans_silhouette": silhouette_score(Z, km.labels_),
            "kmeans_davies_bouldin": davies_bouldin_score(Z, km.labels_),
            "kmeans_calinski_harabasz": calinski_harabasz_score(Z, km.labels_),
            "agglo_silhouette": silhouette_score(Z, ag.labels_),
            "agreement_ARI": adjusted_rand_score(km.labels_, ag.labels_),
        })
    return pd.DataFrame(rows)


def fit_kmeans(df: pd.DataFrame, k: int) -> Pipeline:
    pipe = Pipeline([("prep", cluster_preprocessor()),
                     ("kmeans", KMeans(n_clusters=k, n_init=50, random_state=C.RANDOM_STATE))])
    pipe.fit(df[C.CLUSTER_FEATURES])
    return pipe


def cluster_profiles(df: pd.DataFrame, labels) -> pd.DataFrame:
    d = df.copy()
    d["cluster"] = labels
    for c in YESNO_IN_CLUSTER:
        d[c] = (d[c] == "yes").astype(int)
    agg = d.groupby("cluster").agg(
        size=("G3", "size"),
        mean_G3=("G3", "mean"),
        pass_rate=("passed", "mean"),
        high_risk_rate=("risk_level", lambda s: (s == "High").mean()),
        **{c: (c, "mean") for c in C.CLUSTER_FEATURES},
    )
    agg["share"] = agg["size"] / agg["size"].sum()
    return agg


def name_clusters(profiles: pd.DataFrame, overall: pd.DataFrame) -> tuple[dict[int, str], dict[int, str]]:
    """Return (persona names, data-driven descriptions) per cluster.

    The description lists the 3 most distinctive behaviour features (largest
    standardised gap between the cluster mean and the overall mean). The persona
    name is assigned from those same centroid statistics with simple, documented
    rules; if no rule fits, the description itself is used as the name.
    """
    feats = C.CLUSTER_FEATURES
    mu = overall[feats].copy()
    for c in YESNO_IN_CLUSTER:
        mu[c] = (mu[c] == "yes").astype(int)
    mean, std = mu.mean(), mu.std().replace(0, 1)
    z_all = {int(cl): ((row[feats] - mean) / std).astype(float) for cl, row in profiles.iterrows()}

    descriptions = {}
    for cl, z in z_all.items():
        top = z.abs().sort_values(ascending=False).index[:3]
        descriptions[cl] = ", ".join(("more " if z[f] > 0 else "less ") + READABLE[f] for f in top)

    names: dict[int, str] = {}
    remaining = set(z_all)

    def take(rule_name, score_fn, condition):
        cands = [c for c in remaining if condition(c)]
        if cands:
            best = max(cands, key=score_fn)
            names[best] = rule_name
            remaining.discard(best)

    p = profiles
    take("Disengaged (no higher-ed plans, past failures)", lambda c: -p.loc[c, "higher"],
         lambda c: p.loc[c, "higher"] < 0.5)
    take("School-supported learners", lambda c: p.loc[c, "schoolsup"],
         lambda c: p.loc[c, "schoolsup"] > 0.5)
    take("Social / high-alcohol", lambda c: z_all[c]["Walc"] + z_all[c]["goout"],
         lambda c: z_all[c]["Walc"] > 0.5)
    take("Focused mainstream", lambda c: z_all[c]["studytime"] - z_all[c]["Walc"],
         lambda c: z_all[c]["Walc"] < 0)
    for c in remaining:
        names[c] = descriptions[c].capitalize()
    return names, descriptions


def pca_2d(pipe: Pipeline, df: pd.DataFrame):
    Z = pipe.named_steps["prep"].transform(df[C.CLUSTER_FEATURES])
    pca = PCA(n_components=2, random_state=C.RANDOM_STATE).fit(Z)
    return pca.transform(Z), pca
