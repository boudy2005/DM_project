"""Shared Streamlit helpers: cached service, student input form, charts."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from studentrisk import config as C
from studentrisk.service import ArtifactsMissing, ProjectService

GROUPS = {
    "About the student": ["subject", "school", "sex", "age", "address", "famsize", "Pstatus", "guardian", "reason", "nursery"],
    "Family background": ["Medu", "Fedu", "Mjob", "Fjob", "famrel", "famsup"],
    "Study & school": ["studytime", "failures", "absences", "traveltime", "schoolsup", "paid", "activities", "higher", "internet"],
    "Lifestyle": ["freetime", "goout", "Dalc", "Walc", "health", "romantic"],
    "Prior grades (mid-year mode)": ["G1", "G2"],
}

LABELS = {
    "Medu": ["0 none", "1 primary (4th grade)", "2 5th-9th grade", "3 secondary", "4 higher"],
    "Fedu": ["0 none", "1 primary (4th grade)", "2 5th-9th grade", "3 secondary", "4 higher"],
    "traveltime": [None, "1: <15 min", "2: 15-30 min", "3: 30-60 min", "4: >1 hour"],
    "studytime": [None, "1: <2 hours", "2: 2-5 hours", "3: 5-10 hours", "4: >10 hours"],
}


@st.cache_resource(show_spinner="Loading trained models ...")
def get_service() -> ProjectService:
    return ProjectService()


def service_or_stop() -> ProjectService:
    try:
        svc = get_service()
        _ = svc.classifiers
        return svc
    except ArtifactsMissing as e:
        st.error(str(e))
        st.stop()


def disclaimer(compact: bool = False):
    if compact:
        st.caption("⚠️ Risk estimates are statistical predictions, not definitive judgments about a student, "
                   "and they do not establish causes.")
    else:
        st.warning(C.DISCLAIMER, icon="⚠️")


def mode_selector(key: str = "mode") -> str:
    return st.radio(
        "Prediction mode", list(C.MODES), format_func=lambda m: C.MODES[m]["label"], horizontal=True, key=key,
        help="Early warning uses no grades at all, so it can be used at the start of the year. "
             "Mid-year also uses the first- and second-period grades (G1, G2) and is much more accurate.")


def field_widget(col: str, default, key: str):
    spec = C.SCHEMA[col]
    label = f"{col}"
    help_ = spec["desc"]
    if spec["type"] == "cat":
        opts = spec["values"]
        idx = opts.index(default) if default in opts else 0
        return st.selectbox(label, opts, index=idx, key=key, help=help_)
    lo, hi = spec["min"], spec["max"]
    default = int(min(max(int(round(float(default))), lo), hi))
    if col in LABELS:
        opts = list(range(lo, hi + 1))
        return st.selectbox(label, opts, index=opts.index(default), key=key, help=help_,
                            format_func=lambda v, c=col: LABELS[c][v])
    if hi - lo <= 5:
        return st.slider(label, lo, hi, default, key=key, help=help_)
    return st.number_input(label, min_value=lo, max_value=hi, value=default, step=1, key=key, help=help_)


def student_form(mode: str, defaults: dict, prefix: str) -> dict:
    """Render inputs for every model feature, grouped in tabs. Returns a record dict."""
    feats = C.MODES[mode]["features"]
    record = {}
    groups = {g: [c for c in cols if c in feats] for g, cols in GROUPS.items()}
    groups = {g: cols for g, cols in groups.items() if cols}
    tabs = st.tabs(list(groups))
    for tab, (g, cols) in zip(tabs, groups.items()):
        with tab:
            grid = st.columns(3)
            for i, col in enumerate(cols):
                with grid[i % 3]:
                    record[col] = field_widget(col, defaults.get(col, C.SCHEMA[col].get("values", [0])[0]
                                                                 if C.SCHEMA[col]["type"] == "cat" else C.SCHEMA[col]["min"]),
                                               key=f"{prefix}_{col}")
    return record


def risk_badge(level: str) -> str:
    return f"<span style='background:{C.RISK_COLORS[level]};color:white;padding:4px 12px;border-radius:12px;" \
           f"font-weight:600'>{level} risk</span>"


def proba_bar(result: dict, title: str = "") -> go.Figure:
    labs = C.RISK_LABELS
    vals = [result[f"p_{l}"] for l in labs]
    fig = go.Figure(go.Bar(x=vals, y=labs, orientation="h", marker_color=[C.RISK_COLORS[l] for l in labs],
                           text=[f"{v:.0%}" for v in vals], textposition="auto"))
    fig.update_layout(title=title, xaxis=dict(range=[0, 1], tickformat=".0%", title="Probability"),
                      yaxis=dict(autorange="reversed"), height=230, margin=dict(l=10, r=10, t=40 if title else 10, b=10))
    return fig


def contribution_chart(expl: pd.DataFrame, target: str = "high_risk", top: int = 10) -> go.Figure:
    e = expl.head(top).iloc[::-1]
    scale = 100 if target == "high_risk" else 1
    vals = e["contribution"] * scale
    colors = ["#d1495b" if (v > 0) == (target == "high_risk") else "#00798c" for v in vals]
    labels = [f"{f} = {v}" for f, v in zip(e["feature"], e["student_value"])]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=colors,
                           hovertext=[f"typical value: {t}" for t in e["typical_value"]]))
    unit = "Change in P(High risk), percentage points" if target == "high_risk" else "Change in predicted G3 (points)"
    fig.update_layout(xaxis_title=unit, height=max(260, 32 * len(e) + 80), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def page_header(title: str, subtitle: str):
    st.title(title)
    st.caption(subtitle)
