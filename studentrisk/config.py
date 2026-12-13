"""Central configuration: paths, column groups, risk thresholds and input schema.

Everything that both training and inference depend on lives here, so the
deployed app can never drift from what the models were trained on.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_FOLDS = 5  # 1 of 5 group-stratified folds (~20%) is the held-out test set
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Raw attribute groups (UCI Student Performance, Cortez & Silva 2008)
# ---------------------------------------------------------------------------
# Columns the original authors used to join the two files (see student-merge.R).
# They give an approximate profile fingerprint (the student_id column), not a
# verified identity. Rows with one fingerprint never cross the train/test split.
IDENTITY_COLS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "nursery", "internet",
]

GRADE_COLS = ["G1", "G2", "G3"]
TARGET_REG = "G3"
TARGET_CLS = "risk_level"

BINARY_YESNO = [
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic",
]
NOMINAL = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "subject",
]
CATEGORICAL = NOMINAL + BINARY_YESNO
# Ordinal / count attributes are already integer coded with a meaningful order,
# so they are treated as numeric (scaled), not one-hot encoded.
NUMERIC_BASE = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
PRIOR_GRADES = ["G1", "G2"]

# Raw input columns the user must supply for each prediction mode.
FEATURES_EARLY = CATEGORICAL + NUMERIC_BASE           # no grades, still needs attendance data
FEATURES_MIDYEAR = FEATURES_EARLY + PRIOR_GRADES      # after 1st / 2nd period grades

MODES = {
    "early": {
        "label": "Early warning (no prior grades)",
        "features": FEATURES_EARLY,
    },
    "midyear": {
        "label": "Mid-year (uses G1 and G2)",
        "features": FEATURES_MIDYEAR,
    },
}

# Engineered features (created inside the pipeline by FeatureEngineer)
ENGINEERED_NUMERIC = [
    "alc_weekly", "parent_edu_max", "support_total", "social_score",
    "log_absences", "study_social_ratio",
]
ENGINEERED_BINARY = ["any_failure"]
ENGINEERED_GRADES = ["grade_trend", "grade_avg"]

# ---------------------------------------------------------------------------
# Risk categories
# ---------------------------------------------------------------------------
# Portuguese secondary grades are on a 0-20 scale; 10 is the official pass mark.
# The categories follow the five-level Erasmus conversion used by Cortez & Silva
# (A 16-20, B 14-15, C 12-13, D 10-11, F 0-9), collapsed into three
# actionable groups:
#   High risk   = F       (G3 0-9)   -> failing, needs intervention
#   Medium risk = D or C  (G3 10-13) -> passing but close to the line
#   Low risk    = B or A  (G3 14-20) -> comfortably passing
RISK_BINS = [-0.1, 9.5, 13.5, 20.1]
RISK_LABELS = ["High", "Medium", "Low"]
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}
RISK_COLORS = {"High": "#c0344d", "Medium": "#d08612", "Low": "#0b7fa6"}

# ---------------------------------------------------------------------------
# Behaviour features used for clustering (no grades, no demographics):
# we want groups defined by *how students live and study*, then we look at how
# grades differ across those groups.
# ---------------------------------------------------------------------------
CLUSTER_FEATURES = [
    "studytime", "failures", "absences", "goout", "freetime", "Dalc", "Walc",
    "famrel", "health", "traveltime", "activities", "romantic", "higher",
    "schoolsup", "famsup", "paid", "internet",
]

# ---------------------------------------------------------------------------
# Input schema used for validation of manual input and CSV uploads.
# ---------------------------------------------------------------------------
SCHEMA: dict[str, dict] = {
    "school": {"type": "cat", "values": ["GP", "MS"], "desc": "School (GP = Gabriel Pereira, MS = Mousinho da Silveira)"},
    "sex": {"type": "cat", "values": ["F", "M"], "desc": "Student's sex"},
    "age": {"type": "int", "min": 15, "max": 22, "desc": "Age in years"},
    "address": {"type": "cat", "values": ["U", "R"], "desc": "Home address type (U = urban, R = rural)"},
    "famsize": {"type": "cat", "values": ["LE3", "GT3"], "desc": "Family size (LE3 = 3 or fewer, GT3 = more than 3)"},
    "Pstatus": {"type": "cat", "values": ["T", "A"], "desc": "Parents' cohabitation (T = together, A = apart)"},
    "Medu": {"type": "int", "min": 0, "max": 4, "desc": "Mother's education (0 none, 1 primary, 2 5th-9th grade, 3 secondary, 4 higher)"},
    "Fedu": {"type": "int", "min": 0, "max": 4, "desc": "Father's education (same scale as Medu)"},
    "Mjob": {"type": "cat", "values": ["teacher", "health", "services", "at_home", "other"], "desc": "Mother's job"},
    "Fjob": {"type": "cat", "values": ["teacher", "health", "services", "at_home", "other"], "desc": "Father's job"},
    "reason": {"type": "cat", "values": ["home", "reputation", "course", "other"], "desc": "Reason for choosing this school"},
    "guardian": {"type": "cat", "values": ["mother", "father", "other"], "desc": "Student's guardian"},
    "traveltime": {"type": "int", "min": 1, "max": 4, "desc": "Home-to-school travel time (1 <15 min, 2 15-30 min, 3 30-60 min, 4 >1 hour)"},
    "studytime": {"type": "int", "min": 1, "max": 4, "desc": "Weekly study time (1 <2 h, 2 2-5 h, 3 5-10 h, 4 >10 h)"},
    "failures": {"type": "int", "min": 0, "max": 3, "desc": "Number of past class failures (3 means 3 or more)"},
    "schoolsup": {"type": "cat", "values": ["yes", "no"], "desc": "Extra educational support from school"},
    "famsup": {"type": "cat", "values": ["yes", "no"], "desc": "Family educational support"},
    "paid": {"type": "cat", "values": ["yes", "no"], "desc": "Extra paid classes in the course subject"},
    "activities": {"type": "cat", "values": ["yes", "no"], "desc": "Extra-curricular activities"},
    "nursery": {"type": "cat", "values": ["yes", "no"], "desc": "Attended nursery school"},
    "higher": {"type": "cat", "values": ["yes", "no"], "desc": "Wants to take higher education"},
    "internet": {"type": "cat", "values": ["yes", "no"], "desc": "Internet access at home"},
    "romantic": {"type": "cat", "values": ["yes", "no"], "desc": "In a romantic relationship"},
    "famrel": {"type": "int", "min": 1, "max": 5, "desc": "Quality of family relationships (1 very bad to 5 excellent)"},
    "freetime": {"type": "int", "min": 1, "max": 5, "desc": "Free time after school (1 very low to 5 very high)"},
    "goout": {"type": "int", "min": 1, "max": 5, "desc": "Going out with friends (1 very low to 5 very high)"},
    "Dalc": {"type": "int", "min": 1, "max": 5, "desc": "Workday alcohol consumption (1 very low to 5 very high)"},
    "Walc": {"type": "int", "min": 1, "max": 5, "desc": "Weekend alcohol consumption (1 very low to 5 very high)"},
    "health": {"type": "int", "min": 1, "max": 5, "desc": "Current health status (1 very bad to 5 very good)"},
    "absences": {"type": "int", "min": 0, "max": 93, "desc": "Number of school absences"},
    "subject": {"type": "cat", "values": ["Math", "Portuguese"], "desc": "Course subject"},
    "G1": {"type": "int", "min": 0, "max": 20, "desc": "First period grade (0-20)"},
    "G2": {"type": "int", "min": 0, "max": 20, "desc": "Second period grade (0-20)"},
}

DISCLAIMER = (
    "Risk estimates are statistical predictions based on a study of 1,044 "
    "records from two Portuguese schools (2005-2006). They are **not definitive "
    "judgments** about any student, they do not establish causes, and they should "
    "only be used to start a supportive conversation, never to label, rank or "
    "penalise a student."
)
