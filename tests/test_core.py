"""Tests for data handling, leakage safety, training/inference consistency and validation."""
import json

import numpy as np
import pandas as pd
import pytest

from studentrisk import config as C
from studentrisk.data import load_combined, risk_level, split_train_test
from studentrisk.service import ProjectService
from studentrisk.validation import clean_and_validate, read_csv_flexible


@pytest.fixture(scope="module")
def svc():
    return ProjectService()


@pytest.fixture(scope="module")
def df():
    return load_combined()


def test_dataset_shape_and_quality(df):
    assert len(df) == 395 + 649
    assert df[C.FEATURES_MIDYEAR + ["G3"]].isna().sum().sum() == 0
    assert set(df.subject) == {"Math", "Portuguese"}


def test_risk_thresholds():
    assert list(risk_level([0, 9, 10, 13, 14, 20])) == ["High", "High", "Medium", "Medium", "Low", "Low"]


def test_split_is_group_safe_and_stratified(df):
    train, test = split_train_test(df)
    assert not set(train.student_id) & set(test.student_id)
    assert 0.17 < len(test) / len(df) < 0.23
    for lab in C.RISK_LABELS:
        assert abs((train.risk_level == lab).mean() - (test.risk_level == lab).mean()) < 0.05


def test_saved_split_matches_code(svc, df):
    _, test = split_train_test(df)
    saved = svc.data[svc.data.split == "test"]
    assert len(saved) == len(test)
    assert sorted(saved.student_id) == sorted(test.student_id)


@pytest.mark.parametrize("mode", list(C.MODES))
def test_inference_reproduces_training_metrics(svc, df, mode):
    """Loading the saved pipeline and scoring raw test rows must give exactly the
    test metrics recorded at training time (preprocessing identical at inference)."""
    from sklearn.metrics import f1_score

    _, test = split_train_test(df)
    pred = svc.predict(test[C.MODES[mode]["features"]], mode)
    y = test.risk_level.map(C.RISK_ORDER)
    yhat = pred.risk_level.map(C.RISK_ORDER)
    expected = svc.metrics["modes"][mode]["best_classifier_test"]["macro_f1"]
    assert f1_score(y, yhat, average="macro") == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("mode", list(C.MODES))
def test_predictions_are_valid(svc, df, mode):
    out = svc.predict(df[C.MODES[mode]["features"]].head(50), mode)
    probs = out[[f"p_{l}" for l in C.RISK_LABELS]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1)
    assert out.predicted_G3.between(0, 20).all()
    assert set(out.risk_level) <= set(C.RISK_LABELS)


def test_models_beat_baselines(svc):
    for mode, m in svc.metrics["modes"].items():
        assert m["best_classifier_test"]["macro_f1"] > m["baseline_classifier_test"]["macro_f1"] + 0.2
        assert m["best_regressor_test"]["rmse"] < m["baseline_regressor_test"]["rmse"]


def test_validation_catches_bad_rows():
    good = load_combined().head(3)[C.FEATURES_EARLY].copy()
    bad = good.copy().astype(object)
    bad.loc[bad.index[0], "age"] = 99
    bad.loc[bad.index[1], "sex"] = "X"
    bad.loc[bad.index[2], "absences"] = "many"
    X, rep = clean_and_validate(pd.concat([good, bad], ignore_index=True), "early")
    assert len(X) == 3
    assert {i["column"] for i in rep.row_issues} == {"age", "sex", "absences"}


def test_validation_missing_columns():
    X, rep = clean_and_validate(pd.DataFrame({"age": [16]}), "early")
    assert not rep.ok and "Missing required column" in rep.errors[0]


def test_validation_normalises_case_and_subject():
    row = load_combined().head(1)[C.FEATURES_EARLY].copy()
    row["higher"] = "YES"
    row["subject"] = "mat"
    X, rep = clean_and_validate(row, "early")
    assert rep.ok and not rep.row_issues
    assert X.iloc[0]["higher"] == "yes" and X.iloc[0]["subject"] == "Math"


def test_semicolon_csv_original_uci_file_scores(svc):
    raw = (C.DATA_RAW / "student-mat.csv").read_bytes()
    df_in = read_csv_flexible(raw)
    X, rep = clean_and_validate(df_in, "midyear")  # G1/G2 present in the original file
    assert rep.ok and len(X) == 395
    out = svc.predict(X, "midyear")
    assert len(out) == 395


def test_metrics_json_complete(svc):
    m = svc.metrics
    for key in ("modes", "clustering", "feature_selection_early", "risk_distribution"):
        assert key in m
    assert len(m["modes"]["early"]["cv_classifiers"]) >= 4  # baseline + >= 3 algorithms
    json.dumps(m)


def test_csv_without_subject_uses_chosen_subject(svc):
    df_in = read_csv_flexible((C.DATA_RAW / "student-mat.csv").read_bytes())
    X, rep = clean_and_validate(df_in, "early", default_subject="Math")
    assert rep.ok and (X.subject == "Math").all()
    assert any("Math" in w for w in rep.warnings)
