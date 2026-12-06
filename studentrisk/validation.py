"""Input validation for manual entry and CSV uploads.

Rules come from config.SCHEMA, the same schema used to build the training
features, so inference input always matches what the pipeline expects.
"""
from __future__ import annotations

import io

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
    return pd.read_csv(io.StringIO(text), sep=sep)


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

    if "subject" not in df.columns:
        df["subject"] = default_subject
        rep.warnings.append(f"No 'subject' column found: all rows were scored as **{default_subject}**. "
                            "Add a 'subject' column (Math / Portuguese) for per-row subjects.")

    missing = [c for c in needed if c not in df.columns]
    if missing:
        rep.errors.append(f"Missing required column(s) for this mode: {', '.join(missing)}")
        return df.iloc[0:0], rep

    extra = [c for c in df.columns if c not in needed]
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
