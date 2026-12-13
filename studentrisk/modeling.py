"""Model zoo, group-aware cross-validation, tuning and evaluation helpers."""
from __future__ import annotations

from functools import partial

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C


def high_risk_average_precision(predictions: pd.DataFrame) -> tuple[float, float]:
    """Average precision (PR-AUC) for High risk against the rest, from saved predictions.

    Also returns the share of High records, which is the score of a random ranking.
    Every place that reports PR-AUC (app, report, notebook) calls this function.
    """
    actual = predictions["risk_level"].eq("High")
    return float(average_precision_score(actual, predictions["p_High"])), float(actual.mean())
from .features import build_preprocessor

RS = C.RANDOM_STATE

# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------

def classifiers() -> dict:
    """Baseline + 6 classifiers of different families (linear, tree, ensemble,
    kernel, instance-based). class_weight='balanced' counters the minority
    High-risk class where the estimator supports it."""
    return {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RS, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=RS),
        "SVM (RBF)": SVC(probability=True, class_weight="balanced", random_state=RS),
        "k-NN": KNeighborsClassifier(n_neighbors=15),
    }


def regressors() -> dict:
    return {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=400, random_state=RS, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=RS),
    }


# Hyperparameter grids for the models we tune (prefixed with the pipeline step "model").
CLS_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "Random Forest": {
        "model__n_estimators": [300, 600],
        "model__max_depth": [None, 6, 10],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": ["sqrt", 0.3],
    },
    "Gradient Boosting": {
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [3, None],
        "model__max_leaf_nodes": [15, 31],
        "model__l2_regularization": [0.0, 1.0],
        "model__max_iter": [100, 300],
    },
    "SVM (RBF)": {"model__C": [0.3, 1, 3, 10], "model__gamma": ["scale", 0.01, 0.03]},
}
REG_GRIDS = {
    "Ridge Regression": {"model__alpha": [0.1, 1, 3, 10, 30, 100]},
    "Random Forest": {
        "model__n_estimators": [300, 600],
        "model__max_depth": [None, 8, 12],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": ["sqrt", 0.5, 1.0],
    },
    "Gradient Boosting": {
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [3, None],
        "model__max_leaf_nodes": [15, 31],
        "model__l2_regularization": [0.0, 1.0],
        "model__max_iter": [100, 300],
    },
}

def _high_recall(y_true, y_pred):
    return recall_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)


def cls_scoring():
    from sklearn.metrics import make_scorer

    return {
        "macro_f1": "f1_macro",
        "balanced_acc": "balanced_accuracy",
        "accuracy": "accuracy",
        "high_recall": make_scorer(_high_recall),
    }


REG_SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def make_pipeline(model, mode: str, engineered: bool = True, selector=None) -> Pipeline:
    steps = [("prep", build_preprocessor(mode, engineered))]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(("model", model))
    return Pipeline(steps)


def cv_splitter(kind: str = "cls"):
    if kind == "cls":
        return StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=RS)
    return GroupKFold(n_splits=C.CV_FOLDS)


def xy(df: pd.DataFrame, mode: str, task: str = "cls"):
    X = df[C.MODES[mode]["features"]].copy()
    if task == "cls":
        y = df[C.TARGET_CLS].map(C.RISK_ORDER).to_numpy()
    else:
        y = df[C.TARGET_REG].to_numpy().astype(float)
    return X, y, df["student_id"].to_numpy()


# ---------------------------------------------------------------------------
# Cross-validated comparison
# ---------------------------------------------------------------------------

def compare_classifiers(train: pd.DataFrame, mode: str, models: dict | None = None,
                        engineered: bool = True) -> pd.DataFrame:
    X, y, g = xy(train, mode, "cls")
    rows = []
    for name, est in (models or classifiers()).items():
        t0 = time.time()
        res = cross_validate(make_pipeline(clone(est), mode, engineered), X, y, groups=g,
                             cv=cv_splitter("cls"), scoring=cls_scoring(), n_jobs=-1)
        rows.append({
            "model": name,
            "macro_f1": res["test_macro_f1"].mean(),
            "macro_f1_std": res["test_macro_f1"].std(),
            "balanced_acc": res["test_balanced_acc"].mean(),
            "accuracy": res["test_accuracy"].mean(),
            "high_risk_recall": res["test_high_recall"].mean(),
            "fit_seconds": time.time() - t0,
        })
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def compare_regressors(train: pd.DataFrame, mode: str, models: dict | None = None) -> pd.DataFrame:
    X, y, g = xy(train, mode, "reg")
    rows = []
    for name, est in (models or regressors()).items():
        res = cross_validate(make_pipeline(clone(est), mode), X, y, groups=g,
                             cv=cv_splitter("reg"), scoring=REG_SCORING, n_jobs=-1)
        rows.append({
            "model": name,
            "rmse": -res["test_rmse"].mean(),
            "rmse_std": res["test_rmse"].std(),
            "mae": -res["test_mae"].mean(),
            "r2": res["test_r2"].mean(),
        })
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

def tune(train: pd.DataFrame, mode: str, name: str, task: str = "cls") -> GridSearchCV:
    X, y, g = xy(train, mode, task)
    if task == "cls":
        est, grid, scoring, refit = classifiers()[name], CLS_GRIDS[name], cls_scoring(), "macro_f1"
    else:
        est, grid, scoring, refit = regressors()[name], REG_GRIDS[name], REG_SCORING, "rmse"
    search = GridSearchCV(make_pipeline(clone(est), mode), grid, scoring=scoring, refit=refit,
                          cv=cv_splitter(task), n_jobs=-1)
    search.fit(X, y, groups=g)
    return search


# ---------------------------------------------------------------------------
# Evaluation on the held-out test set
# ---------------------------------------------------------------------------

def evaluate_classifier(model, test: pd.DataFrame, mode: str) -> dict:
    X, y, _ = xy(test, mode, "cls")
    pred = model.predict(X)
    proba = model.predict_proba(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro"),
        "high_risk_recall": _high_recall(y, pred),
        "high_risk_precision": precision_score(y, pred, labels=[0], average="macro", zero_division=0),
        "roc_auc_ovr": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
        "per_class_f1": dict(zip(C.RISK_LABELS, f1_score(y, pred, average=None, labels=[0, 1, 2]).tolist())),
        "per_class_recall": dict(zip(C.RISK_LABELS, recall_score(y, pred, average=None, labels=[0, 1, 2]).tolist())),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def evaluate_regressor(model, test: pd.DataFrame, mode: str) -> dict:
    X, y, _ = xy(test, mode, "reg")
    pred = np.clip(model.predict(X), 0, 20)
    # Agreement of the regression output with the risk categories
    from .data import risk_level

    cat_true, cat_pred = risk_level(y), risk_level(pred)
    return {
        "rmse": root_mean_squared_error(y, pred),
        "mae": mean_absolute_error(y, pred),
        "r2": r2_score(y, pred),
        "within_2_points": float(np.mean(np.abs(y - pred) <= 2)),
        "category_agreement": float(np.mean(cat_true.values == cat_pred.values)),
    }


# ---------------------------------------------------------------------------
# Feature selection / reduction comparison
# ---------------------------------------------------------------------------

def feature_selection_experiment(train: pd.DataFrame, mode: str, base_model) -> pd.DataFrame:
    """Compare the full feature set with filter, wrapper, embedded and
    projection approaches. Selection is inside the pipeline, so it is re-fitted
    on each training fold (no selection leakage)."""
    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    variants = {
        "All features (no engineering)": (None, False),
        "All features + engineered": (None, True),
        "Filter: SelectKBest MI (k=10)": (SelectKBest(partial(mutual_info_classif, random_state=RS), k=10), True),
        "Filter: SelectKBest MI (k=20)": (SelectKBest(partial(mutual_info_classif, random_state=RS), k=20), True),
        "Wrapper: RFE-LogReg (k=15)": (RFE(lr, n_features_to_select=15, step=3), True),
        "Embedded: ExtraTrees importance (median)": (
            SelectFromModel(ExtraTreesClassifier(n_estimators=300, random_state=RS), threshold="median"), True),
        "Projection: PCA (95% variance)": (PCA(n_components=0.95, random_state=RS), True),
        "Projection: PCA (10 components)": (PCA(n_components=10, random_state=RS), True),
    }
    X, y, g = xy(train, mode, "cls")
    rows = []
    for name, (selector, eng) in variants.items():
        pipe = make_pipeline(clone(base_model), mode, engineered=eng,
                             selector=clone(selector) if selector is not None else None)
        res = cross_validate(pipe, X, y, groups=g, cv=cv_splitter("cls"), scoring=cls_scoring(), n_jobs=-1)
        pipe.fit(X, y)
        n_feats = _n_features_after(pipe)
        rows.append({
            "variant": name,
            "n_features": n_feats,
            "macro_f1": res["test_macro_f1"].mean(),
            "macro_f1_std": res["test_macro_f1"].std(),
            "balanced_acc": res["test_balanced_acc"].mean(),
            "high_risk_recall": res["test_high_recall"].mean(),
        })
    return pd.DataFrame(rows)


def _n_features_after(pipe: Pipeline) -> int:
    if "select" in pipe.named_steps:
        sel = pipe.named_steps["select"]
        if hasattr(sel, "n_components_"):
            return int(sel.n_components_)
        return int(sel.get_support().sum())
    return len(pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out())


def selected_feature_names(pipe: Pipeline) -> list[str]:
    names = np.array(pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out())
    if "select" in pipe.named_steps and hasattr(pipe.named_steps["select"], "get_support"):
        return names[pipe.named_steps["select"].get_support()].tolist()
    return names.tolist()
