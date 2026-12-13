"""End-to-end training: produces every model and artifact used by the web app.

Run from the repository root:
    python -m studentrisk.train
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

from . import __version__
from . import config as C
from .clustering import cluster_profiles, fit_kmeans, k_selection, name_clusters, pca_2d
from .data import dataset_card, load_combined, split_train_test
from .explain import global_importance, reference_profile
from .modeling import (
    CLS_GRIDS,
    REG_GRIDS,
    compare_classifiers,
    compare_regressors,
    evaluate_classifier,
    evaluate_regressor,
    feature_selection_experiment,
    tune,
    xy,
)

CLUSTER_K_RANGE = (3, 6)  # actionable number of groups; k=2 only splits "engaged vs not"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


TIE_TOLERANCE = 0.01


def select_best(rows: list[dict]) -> str:
    """Model selection on *training-set CV only* (the test set never chooses).

    Models whose CV macro-F1 is within TIE_TOLERANCE of the best are treated as
    tied (0.01 is about half the fold-to-fold std of ~0.02, so smaller gaps are
    noise). Among tied models we prefer the one with the highest CV recall on the
    High-risk class, because missing a failing student is the costliest error
    for an early-warning system.
    """
    top = max(r["cv_macro_f1"] for r in rows)
    tied = [r for r in rows if top - r["cv_macro_f1"] <= TIE_TOLERANCE]
    return max(tied, key=lambda r: r["cv_high_risk_recall"])["model"]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def train_mode(train: pd.DataFrame, test: pd.DataFrame, mode: str) -> dict:
    out: dict = {"mode": mode, "label": C.MODES[mode]["label"]}

    # ---------------- classification ----------------
    log(f"[{mode}] comparing classifiers (5-fold group CV)")
    cv_cls = compare_classifiers(train, mode)
    cv_cls.to_csv(C.ARTIFACTS_DIR / f"cv_classifiers_{mode}.csv", index=False)
    out["cv_classifiers"] = cv_cls.to_dict(orient="records")

    tuned, tuned_rows = {}, []
    for name in CLS_GRIDS:
        log(f"[{mode}] tuning {name}")
        s = tune(train, mode, name, "cls")
        tuned[name] = s
        res = s.cv_results_
        i = s.best_index_
        tuned_rows.append({
            "model": name,
            "best_params": {k.replace("model__", ""): v for k, v in s.best_params_.items()},
            "cv_macro_f1": res["mean_test_macro_f1"][i],
            "cv_macro_f1_std": res["std_test_macro_f1"][i],
            "cv_balanced_acc": res["mean_test_balanced_acc"][i],
            "cv_high_risk_recall": res["mean_test_high_recall"][i],
            "test": evaluate_classifier(s.best_estimator_, test, mode),
        })
    best_name = select_best(tuned_rows)
    best_cls = tuned[best_name].best_estimator_
    out["tuned_classifiers"] = tuned_rows
    out["best_classifier"] = best_name
    out["best_classifier_test"] = next(r["test"] for r in tuned_rows if r["model"] == best_name)

    # Baseline on test for reference
    from sklearn.dummy import DummyClassifier
    from .modeling import make_pipeline

    Xtr, ytr, _ = xy(train, mode, "cls")
    base = make_pipeline(DummyClassifier(strategy="most_frequent"), mode).fit(Xtr, ytr)
    out["baseline_classifier_test"] = evaluate_classifier(base, test, mode)

    # ---------------- regression ----------------
    log(f"[{mode}] comparing regressors")
    cv_reg = compare_regressors(train, mode)
    cv_reg.to_csv(C.ARTIFACTS_DIR / f"cv_regressors_{mode}.csv", index=False)
    out["cv_regressors"] = cv_reg.to_dict(orient="records")

    reg_rows, reg_tuned = [], {}
    for name in REG_GRIDS:
        log(f"[{mode}] tuning regressor {name}")
        s = tune(train, mode, name, "reg")
        reg_tuned[name] = s
        reg_rows.append({
            "model": name,
            "best_params": {k.replace("model__", ""): v for k, v in s.best_params_.items()},
            "cv_rmse": -s.cv_results_["mean_test_rmse"][s.best_index_],
            "cv_r2": s.cv_results_["mean_test_r2"][s.best_index_],
            "test": evaluate_regressor(s.best_estimator_, test, mode),
        })
    best_reg_name = min(reg_rows, key=lambda r: r["cv_rmse"])["model"]
    best_reg = reg_tuned[best_reg_name].best_estimator_
    out["tuned_regressors"] = reg_rows
    out["best_regressor"] = best_reg_name
    out["best_regressor_test"] = next(r["test"] for r in reg_rows if r["model"] == best_reg_name)
    from sklearn.dummy import DummyRegressor

    Xr, yr, _ = xy(train, mode, "reg")
    base_r = make_pipeline(DummyRegressor(), mode).fit(Xr, yr)
    out["baseline_regressor_test"] = evaluate_regressor(base_r, test, mode)

    # ---------------- importance (on held-out test) ----------------
    log(f"[{mode}] permutation importance")
    Xte, yte, _ = xy(test, mode, "cls")
    imp = global_importance(best_cls, Xte, yte, scoring="f1_macro")
    imp.to_csv(C.ARTIFACTS_DIR / f"feature_importance_{mode}.csv", index=False)
    Xte_r, yte_r, _ = xy(test, mode, "reg")
    imp_r = global_importance(best_reg, Xte_r, yte_r, scoring="neg_root_mean_squared_error")
    imp_r.to_csv(C.ARTIFACTS_DIR / f"feature_importance_reg_{mode}.csv", index=False)
    out["top_features"] = imp.head(10).to_dict(orient="records")
    out["top_features_regression"] = imp_r.head(10).to_dict(orient="records")

    # ---------------- test predictions (for dashboards & threshold what-if) -----
    proba = best_cls.predict_proba(Xte)
    preds = test[["student_id", "subject", "G3", "risk_level"]].copy()
    for j, lab in enumerate(C.RISK_LABELS):
        preds[f"p_{lab}"] = proba[:, list(best_cls.classes_).index(j)]
    preds["pred_risk"] = [C.RISK_LABELS[k] for k in best_cls.predict(Xte)]
    preds["pred_G3"] = np.clip(best_reg.predict(Xte_r), 0, 20)
    preds.to_csv(C.ARTIFACTS_DIR / f"test_predictions_{mode}.csv", index=False)

    joblib.dump(best_cls, C.MODELS_DIR / f"classifier_{mode}.joblib")
    joblib.dump(best_reg, C.MODELS_DIR / f"regressor_{mode}.joblib")
    return out


def main():
    for d in (C.MODELS_DIR, C.ARTIFACTS_DIR, C.DATA_PROCESSED, C.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load_combined()
    train, test = split_train_test(df)
    df["split"] = np.where(df.index.isin(test.index), "test", "train")
    log(f"data: {len(df)} rows, {df.student_id.nunique()} reconstructed profile keys; "
        f"train {len(train)} / test {len(test)}")
    dataset_card(df).to_csv(C.ARTIFACTS_DIR / "dataset_card.csv", index=False)

    metrics: dict = {
        "version": __version__,
        "n_rows": len(df),
        "n_students": int(df.student_id.nunique()),
        "n_train": len(train),
        "n_test": len(test),
        "risk_distribution": df.risk_level.value_counts().to_dict(),
        "risk_thresholds": {"High": "G3 0-9 (fail)", "Medium": "G3 10-13", "Low": "G3 14-20"},
        "modes": {},
    }
    for mode in C.MODES:
        metrics["modes"][mode] = train_mode(train, test, mode)

    # ---------------- feature selection study (early-warning mode) ------------
    log("feature selection experiment")
    best_name = metrics["modes"]["early"]["best_classifier"]
    best_params = next(r["best_params"] for r in metrics["modes"]["early"]["tuned_classifiers"]
                       if r["model"] == best_name)
    from .modeling import classifiers

    base_model = classifiers()[best_name].set_params(**best_params)
    fs = feature_selection_experiment(train, "early", base_model)
    fs.to_csv(C.ARTIFACTS_DIR / "feature_selection_early.csv", index=False)
    metrics["feature_selection_early"] = {"model": best_name, "results": fs.to_dict(orient="records")}

    # ---------------- clustering ----------------
    log("clustering")
    ks = k_selection(df)
    ks.to_csv(C.ARTIFACTS_DIR / "k_selection.csv", index=False)
    cand = ks[(ks.k >= CLUSTER_K_RANGE[0]) & (ks.k <= CLUSTER_K_RANGE[1])]
    k = int(cand.sort_values("kmeans_silhouette", ascending=False).iloc[0]["k"])
    km = fit_kmeans(df, k)
    labels = km.predict(df[C.CLUSTER_FEATURES])
    Z = km.named_steps["prep"].transform(df[C.CLUSTER_FEATURES])
    ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
    prof = cluster_profiles(df, labels)
    names, descriptions = name_clusters(prof, df)
    prof.insert(0, "name", [names[i] for i in prof.index])
    prof.insert(1, "description", [descriptions[i] for i in prof.index])
    prof.to_csv(C.ARTIFACTS_DIR / "cluster_profiles.csv")
    coords, pca = pca_2d(km, df)
    df["cluster"] = labels
    df["cluster_name"] = df["cluster"].map(names)
    df["pc1"], df["pc2"] = coords[:, 0], coords[:, 1]
    metrics["clustering"] = {
        "k": k,
        "selection_rule": f"highest K-Means silhouette for k in {CLUSTER_K_RANGE}",
        "descriptions": descriptions,
        "silhouette_kmeans": float(silhouette_score(Z, labels)),
        "silhouette_agglomerative": float(silhouette_score(Z, ag.labels_)),
        "ari_kmeans_vs_agglomerative": float(adjusted_rand_score(labels, ag.labels_)),
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "names": names,
        "profiles": prof.reset_index().to_dict(orient="records"),
    }
    joblib.dump({"pipeline": km, "names": names, "descriptions": descriptions, "pca": pca}, C.MODELS_DIR / "clusterer.joblib")

    # ---------------- data + references for the app ----------------
    df.to_csv(C.DATA_PROCESSED / "students_enriched.csv", index=False)
    refs = {mode: reference_profile(train, C.MODES[mode]["features"]) for mode in C.MODES}
    with open(C.ARTIFACTS_DIR / "reference_profiles.json", "w") as f:
        json.dump(refs, f, indent=2, default=_json_default)

    metrics["training_seconds"] = round(time.time() - t0, 1)
    with open(C.ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=_json_default)
    log(f"done in {metrics['training_seconds']} s")
    for mode in C.MODES:
        m = metrics["modes"][mode]
        t = m["best_classifier_test"]
        r = m["best_regressor_test"]
        log(f"[{mode}] best clf {m['best_classifier']}: test macro-F1 {t['macro_f1']:.3f}, "
            f"high-risk recall {t['high_risk_recall']:.3f} | best reg {m['best_regressor']}: "
            f"RMSE {r['rmse']:.2f}, R2 {r['r2']:.3f}")
    log(f"clusters: k={k}, names={names}")


if __name__ == "__main__":
    main()
