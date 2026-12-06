"""Feature engineering and preprocessing, packaged as scikit-learn transformers.

All transformations live inside the model Pipeline, so they are fitted on the
training folds only (no leakage) and applied identically at inference time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def _yes(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.lower() == "yes").astype(int)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain features. Stateless (no fitted parameters), so it cannot leak.

    alc_weekly         weighted weekly alcohol: (5*Dalc + 2*Walc) / 7
    parent_edu_max     highest parental education (0-4)
    support_total      number of support sources: schoolsup + famsup + paid
    social_score       goout + freetime (2-10)
    log_absences       log(1 + absences), tames the heavy right tail
    study_social_ratio studytime / goout, effort relative to socialising
    any_failure        1 if the student failed any previous class
    grade_trend        G2 - G1           (mid-year mode only)
    grade_avg          (G1 + G2) / 2     (mid-year mode only)
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if not self.enabled:
            return X
        X["alc_weekly"] = (5 * X["Dalc"] + 2 * X["Walc"]) / 7
        X["parent_edu_max"] = np.maximum(X["Medu"], X["Fedu"])
        X["support_total"] = _yes(X["schoolsup"]) + _yes(X["famsup"]) + _yes(X["paid"])
        X["social_score"] = X["goout"] + X["freetime"]
        X["log_absences"] = np.log1p(X["absences"])
        X["study_social_ratio"] = X["studytime"] / X["goout"]
        X["any_failure"] = (X["failures"] > 0).astype(int)
        if "G1" in X.columns and "G2" in X.columns:
            X["grade_trend"] = X["G2"] - X["G1"]
            X["grade_avg"] = (X["G1"] + X["G2"]) / 2
        return X


def numeric_columns(mode: str, engineered: bool = True) -> list[str]:
    cols = list(C.NUMERIC_BASE)
    if mode == "midyear":
        cols += C.PRIOR_GRADES
    if engineered:
        cols += C.ENGINEERED_NUMERIC + C.ENGINEERED_BINARY
        if mode == "midyear":
            cols += C.ENGINEERED_GRADES
    return cols


def build_preprocessor(mode: str, engineered: bool = True) -> Pipeline:
    """FeatureEngineer -> ColumnTransformer(scale numerics, one-hot categoricals)."""
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    ct = ColumnTransformer(
        [("num", num, numeric_columns(mode, engineered)), ("cat", cat, C.CATEGORICAL)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FeatureEngineer(enabled=engineered)), ("columns", ct)])


def transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    return list(preprocessor.named_steps["columns"].get_feature_names_out())
