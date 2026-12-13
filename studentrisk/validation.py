"""Input validation for manual entry and CSV uploads.

Rules come from config.SCHEMA, the same schema used to build the training
features, so inference input always matches what the pipeline expects.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import config as C


class ValidationReport:
    def __init__(self):
        self.errors: list[str] = []      # problems that block scoring entirely
        self.row_issues: list[dict] = []  # problems with specific rows (rows skipped)
        self.warnings: list[str] = []

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.row_issues, columns=["row", "column", "value", "problem"])


def read_csv_flexible(raw: bytes | str) -> pd.DataFrame:
    """Read a CSV that may use ';' (original UCI files) or ',' as separator."""
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    first = text.splitlines()[0] if text else ""
    sep = ";" if first.count(";") > first.count(",") else ","
    import csv

    reader = csv.reader(io.StringIO(text), delimiter=sep)
    header = [c.strip() for c in next(reader, [])]
    if len(set(header)) != len(header) or not all(header):
        raise ValueError("Every column must have a unique, non-empty name.")
    for n, row in enumerate(reader, start=2):
        if row and len(row) != len(header):
            raise ValueError(f"Line {n} contains {len(row)} fields. Expected {len(header)}.")
    data = pd.read_csv(io.StringIO(text), sep=sep)
    data.columns = header
    return data


_SUBJECT_ALIASES = {"math": "Math", "mat": "Math", "mathematics": "Math",
                    "portuguese": "Portuguese", "por": "Portuguese", "port": "Portuguese"}


def clean_and_validate(df: pd.DataFrame, mode: str, default_subject: str = "Portuguese") -> tuple[pd.DataFrame, ValidationReport]:
    """Return (valid_rows_with_model_columns, report). Invalid rows are dropped
    and listed in the report; nothing is silently guessed except harmless
    normalisation (whitespace, case of yes/no, subject aliases)."""
    rep = ValidationReport()
    needed = C.MODES[mode]["features"]
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if not df.columns.is_unique:
        rep.errors.append("Duplicate column names after removing spaces. Please use unique headers.")
        return df.iloc[0:0], rep
    if "subject" not in df.columns:
        df["subject"] = default_subject
        rep.warnings.append(f"No 'subject' column found: all rows were scored as **{default_subject}**. "
                            "Add a 'subject' column (Math / Portuguese) for per-row subjects.")

    missing = [c for c in needed if c not in df.columns]
    if missing:
        rep.errors.append(f"Missing required column(s) for this mode: {', '.join(missing)}")
        return df.iloc[0:0], rep

    extra = [c for c in df.columns if c not in needed and c != "G3"]
    if extra:
        rep.warnings.append(f"Ignored {len(extra)} extra column(s): {', '.join(map(str, extra[:12]))}"
                            + (" ..." if len(extra) > 12 else ""))

    out = df[needed].copy()
    bad_rows: set[int] = set()
    for col in needed:
        spec = C.SCHEMA[col]
        if spec["type"] == "cat":
            s = out[col].astype(str).str.strip().str.strip('"')
            if col == "subject":
                s = s.map(lambda v: _SUBJECT_ALIASES.get(v.lower(), v))
            elif spec["values"] == ["yes", "no"]:
                s = s.str.lower()
            out[col] = s
            invalid = ~s.isin(spec["values"])
            for i in out.index[invalid]:
                rep.row_issues.append({"row": int(i) + 1, "column": col, "value": df.loc[i, col],
                                       "problem": f"must be one of {spec['values']}"})
            bad_rows |= set(out.index[invalid])
        else:
            num = pd.to_numeric(out[col], errors="coerce")
            not_num = num.isna()
            out_of_range = ~not_num & ((num < spec["min"]) | (num > spec["max"]))
            not_int = ~not_num & (num.round() != num)
            for i in out.index[not_num]:
                rep.row_issues.append({"row": int(i) + 1, "column": col, "value": df.loc[i, col],
                                       "problem": "missing or not a number"})
            for i in out.index[out_of_range]:
                rep.row_issues.append({"row": int(i) + 1, "column": col, "value": df.loc[i, col],
                                       "problem": f"out of range [{spec['min']}, {spec['max']}]"})
            for i in out.index[not_int]:
                rep.row_issues.append({"row": int(i) + 1, "column": col, "value": df.loc[i, col],
                                       "problem": "must be a whole number"})
            bad_rows |= set(out.index[not_num | out_of_range | not_int])
            out[col] = num
    valid = out.drop(index=sorted(bad_rows))
    for col in needed:
        if C.SCHEMA[col]["type"] != "cat":
            valid[col] = valid[col].astype(int)
    if len(valid) == 0 and len(out) > 0:
        rep.errors.append("No valid rows to score - see the row-level problems below.")
    if len(out) == 0:
        rep.errors.append("The file contains no data rows.")
    return valid, rep


def validate_single(record: dict, mode: str) -> tuple[pd.DataFrame, ValidationReport]:
    return clean_and_validate(pd.DataFrame([record]), mode)


def scored_frame(raw: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Keep original columns on re-upload, including row IDs and previous predictions."""
    names = {"risk_level": "predicted_risk", "p_High": "pred_p_High",
             "p_Medium": "pred_p_Medium", "p_Low": "pred_p_Low",
             "predicted_G3": "predicted_G3", "cluster_name": "behaviour_group"}
    out = raw.loc[predictions.index].copy()
    reserved = {"row", *names.values()}
    for name in sorted(reserved.intersection(out.columns)):
        label = "input_" + name
        while label in out.columns:
            label = "input_" + label
        out = out.rename(columns={name: label})
    out.insert(0, "row", predictions.index + 1)
    return out.join(predictions[list(names)].rename(columns=names))


def grade_metrics(out: pd.DataFrame):
    """G3 is optional ground truth, never an input. Only integer marks from 0 to 20 count."""
    from .data import risk_level

    # True/False are not grades, although pandas would read them as 1 and 0.
    raw = out["G3"].map(lambda v: None if isinstance(v, (bool, np.bool_)) else v)
    marks = pd.to_numeric(raw, errors="coerce")
    valid = marks.between(0, 20) & marks.eq(marks.round())
    grades = marks.loc[valid]
    if grades.empty:
        return 0, None, None
    accuracy = risk_level(grades).eq(out.loc[valid, "predicted_risk"]).mean()
    mae = (grades - out.loc[valid, "predicted_G3"]).abs().mean()
    return len(grades), float(accuracy), float(mae)
