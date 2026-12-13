"""Loading, combining and labelling the UCI Student Performance data."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import config as C


def load_subject(subject: str) -> pd.DataFrame:
    """Load one of the two raw files ('Math' or 'Portuguese')."""
    fname = {"Math": "student-mat.csv", "Portuguese": "student-por.csv"}[subject]
    df = pd.read_csv(C.DATA_RAW / fname, sep=";")
    # In the math file G1/G2 are quoted strings -> make all grades integers.
    for col in C.GRADE_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    df["subject"] = subject
    return df


def student_id(df: pd.DataFrame) -> pd.Series:
    """Reconstructed profile fingerprint built from 13 demographic and family answers.

    This is not a verified student identifier: the dataset has none, and
    different people can share a profile (some profiles occur on more than one
    row of the same course file). 366 profiles occur in both files. The
    authors' R script, which joins the files on the same 13 columns, returns
    382 row pairs because repeated profiles match more than once. Rows that
    share a fingerprint are always kept in one split. The column keeps the
    name ``student_id`` so that saved artifacts stay compatible.
    """
    key = df[C.IDENTITY_COLS].astype(str).agg("|".join, axis=1)
    return key.map(lambda s: hashlib.md5(s.encode()).hexdigest()[:10])


def risk_level(g3) -> pd.Series:
    """Map final grade(s) G3 (0-20) to High / Medium / Low risk."""
    return pd.cut(pd.Series(g3), bins=C.RISK_BINS, labels=C.RISK_LABELS).astype(str)


def load_combined() -> pd.DataFrame:
    """Both subjects stacked, with subject, student_id and risk label added."""
    df = pd.concat([load_subject("Math"), load_subject("Portuguese")], ignore_index=True)
    df["student_id"] = student_id(df)
    df[C.TARGET_CLS] = risk_level(df[C.TARGET_REG]).values
    df["passed"] = (df[C.TARGET_REG] >= 10).astype(int)
    return df


def dataset_card(df: pd.DataFrame) -> pd.DataFrame:
    """Attribute-level description table (name, type, values, meaning)."""
    rows = []
    for col in [c for c in df.columns if c in C.SCHEMA or c == "G3"]:
        spec = C.SCHEMA.get(col, {"type": "int", "desc": "Final grade (0-20) - regression target"})
        s = df[col]
        if spec["type"] == "cat":
            values = ", ".join(sorted(map(str, s.unique())))
            kind = "binary" if s.nunique() == 2 else "nominal"
        else:
            values = f"{s.min()} - {s.max()}"
            kind = "numeric (ordinal/count)"
        rows.append({
            "attribute": col,
            "kind": kind,
            "dtype": str(s.dtype),
            "values": values,
            "n_unique": s.nunique(),
            "missing": int(s.isna().sum()),
            "description": spec["desc"],
        })
    return pd.DataFrame(rows)


def split_train_test(df: pd.DataFrame):
    """Group-aware, risk-stratified hold-out split (~20% test).

    Uses StratifiedGroupKFold so (1) the High/Medium/Low proportions are kept
    and (2) no student_id appears in both parts.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    sgkf = StratifiedGroupKFold(n_splits=C.TEST_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(df, df[C.TARGET_CLS], groups=df["student_id"]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    assert not set(train["student_id"]) & set(test["student_id"]), "student leakage"
    return train, test


def encode_target(labels) -> np.ndarray:
    return np.array([C.RISK_ORDER[str(v)] for v in labels])


def decode_target(codes) -> list[str]:
    return [C.RISK_LABELS[int(c)] for c in codes]
