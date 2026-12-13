"""Shared Streamlit helpers: cached service, page furniture, student input form and charts."""
from __future__ import annotations

import sys
from html import escape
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

# What people read. The dataset column name stays in each field's help text.
FIELD_LABELS = {
    "subject": "Subject", "school": "School", "sex": "Sex", "age": "Age", "address": "Home address",
    "famsize": "Family size", "Pstatus": "Parents live together", "guardian": "Guardian",
    "reason": "Why this school", "nursery": "Attended nursery school", "Medu": "Mother's education",
    "Fedu": "Father's education", "Mjob": "Mother's job", "Fjob": "Father's job", "famrel": "Family relationships",
    "famsup": "Family study support", "studytime": "Weekly study time", "failures": "Past class failures",
    "absences": "Absences", "traveltime": "Travel time to school", "schoolsup": "Extra school support",
    "paid": "Paid extra classes", "activities": "Extracurricular activities", "higher": "Wants higher education",
    "internet": "Internet at home", "freetime": "Free time after school", "goout": "Going out with friends",
    "Dalc": "Workday alcohol use", "Walc": "Weekend alcohol use", "health": "Health", "romantic": "In a relationship",
    "G1": "G1", "G2": "G2", "G3": "Final grade (G3)",
}

VALUE_LABELS = {
    "school": {"GP": "GP (Gabriel Pereira)", "MS": "MS (Mousinho da Silveira)"}, "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"}, "famsize": {"LE3": "3 people or fewer", "GT3": "More than 3 people"},
    "Pstatus": {"T": "Yes, together", "A": "No, apart"},
}

LABELS = {
    "Medu": ["0 none", "1 primary (4th grade)", "2 5th-9th grade", "3 secondary", "4 higher"],
    "Fedu": ["0 none", "1 primary (4th grade)", "2 5th-9th grade", "3 secondary", "4 higher"],
    "traveltime": [None, "1: <15 min", "2: 15-30 min", "3: 30-60 min", "4: >1 hour"],
    "studytime": [None, "1: <2 hours", "2: 2-5 hours", "3: 5-10 hours", "4: >10 hours"],
}

GRADE_BANDS = [("High", "High risk", "0 to 9", 0.0, 9.5), ("Medium", "Medium", "10 to 13", 9.5, 13.5),
               ("Low", "Low", "14 to 20", 13.5, 20.0)]


def field_name(col: str) -> str:
    return FIELD_LABELS.get(col, col)


def value_name(col: str, value) -> str:
    if col in VALUE_LABELS:
        return VALUE_LABELS[col].get(value, str(value))
    if value in ("yes", "no"):
        return value.capitalize()
    if col in LABELS:
        return LABELS[col][int(value)]
    return str(value).replace("_", " ")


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


# ------------------------------------------------------------------ page furniture
def page_header(title: str, subtitle: str):
    st.title(title, anchor=False)
    st.html(f'<div class="pagehead"><p>{escape(subtitle)}</p></div>')


def card(name: str, title: str | None = None, hint: str | None = None, height="content"):
    """A white surface for one topic. ``name`` must be unique on the page."""
    box = st.container(border=True, key=f"card_{name}", height=height)
    if title:
        box.subheader(title, anchor=False)
    if hint:
        box.caption(hint)
    return box


def disclaimer(compact: bool = False):
    if compact:
        st.html('<div class="notice"><b>Not a verdict.</b>Risk estimates are statistical predictions, not definitive '
                'judgments about a student, and they do not establish causes.</div>')
    else:
        st.warning(C.DISCLAIMER, icon=":material/info:")


def risk_badge(level: str) -> str:
    return f'<span class="badge {level}"><i></i>{level} risk</span>'


def grade_ruler(pins: list[tuple], spread: tuple | None = None):
    """The 0-20 grade scale with its three risk bands and the pass mark at 10.

    ``pins`` holds (grade, label) pairs: the first sits above the scale, a second one below it.
    ``spread`` shades a range of grades on the scale.
    """
    place = lambda v: min(max(v / 20 * 100, 0), 100)

    def lane(pin, css, below=False):
        value, label = pin
        x = min(max(place(value), 7), 93)  # keep the text inside the card
        return (f'<div class="lane{" below" if below else ""}"><span class="pin {css}" style="left:{x:.1f}%">'
                f'{escape(label)}</span></div>')

    bands = "".join(f'<span style="width:{(hi - lo) / 20 * 100:.2f}%;background:{C.RISK_COLORS[key]}"></span>'
                    for key, _, _, lo, hi in GRADE_BANDS)
    names = "".join(f'<div style="width:{(hi - lo) / 20 * 100:.2f}%"><b>{name}</b>{marks}</div>'
                    for _, name, marks, lo, hi in GRADE_BANDS)
    shade = ""
    if spread:
        lo, hi = place(spread[0]), place(spread[1])
        shade = f'<i class="range" style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></i>'
    html = '<div class="ruler" role="img" aria-label="' + escape(
        "Grade scale from 0 to 20. " + ". ".join(label for _, label in pins)) + '">'
    html += lane(pins[0], "ghost" if len(pins) > 1 else "")
    html += f'<div class="track">{bands}{shade}</div>'
    if len(pins) > 1:
        html += lane(pins[1], "", below=True)
    st.html(html + f'<div class="names">{names}</div></div>')


# ------------------------------------------------------------------------- charts
def show_chart(fig: go.Figure, height: int | None = None, key: str | None = None):
    """One look for every Plotly chart. Only layout is touched, never the data."""
    has_title = bool(fig.layout.title.text)
    fig.update_layout(height=height or fig.layout.height or 380, margin=dict(l=8, r=8, b=8, t=64 if has_title else 34),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(bgcolor="#0e1a2e", bordercolor="#0e1a2e", font=dict(color="#ffffff")),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""))
    if has_title:
        fig.update_layout(title=dict(x=0, xanchor="left", font=dict(size=15)))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})


def proba_bar(result: dict, title: str = "") -> go.Figure:
    labs = C.RISK_LABELS
    vals = [result[f"p_{l}"] for l in labs]
    fig = go.Figure(go.Bar(x=vals, y=labs, orientation="h", marker_color=[C.RISK_COLORS[l] for l in labs],
                           text=[f"{v:.0%}" for v in vals], textposition="auto", textangle=0, cliponaxis=False,
                           hovertemplate="%{y} risk: %{x:.1%}<extra></extra>"))
    fig.update_layout(title=title, xaxis=dict(range=[0, 1], tickformat=".0%", title="Probability"),
                      yaxis=dict(autorange="reversed", title="Risk level"), height=230)
    return fig


def contribution_chart(expl: pd.DataFrame, target: str = "high_risk", top: int = 10) -> go.Figure:
    e = expl.head(top).iloc[::-1]
    scale = 100 if target == "high_risk" else 1
    vals = e["contribution"] * scale
    colors = [C.RISK_COLORS["High"] if (v > 0) == (target == "high_risk") else C.RISK_COLORS["Low"] for v in vals]
    labels = [f"{field_name(f)}: {value_name(f, v)}" if f in C.SCHEMA else f"{f} = {v}"
              for f, v in zip(e["feature"], e["student_value"])]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=colors,
                           hovertext=[f"typical value: {t}" for t in e["typical_value"]]))
    unit = "Change in P(High risk), percentage points" if target == "high_risk" else "Change in predicted G3 (points)"
    fig.update_layout(xaxis_title=unit, height=max(260, 32 * len(e) + 80))
    return fig


# -------------------------------------------------------------------------- inputs
def mode_selector(key: str = "mode") -> str:
    return st.radio(
        "Prediction mode", list(C.MODES), format_func=lambda m: C.MODES[m]["label"], horizontal=True, key=key,
        help="Early warning excludes grades but still uses recorded absences. The data has no attendance cutoff date. "
             "Mid-year also uses the first- and second-period grades (G1, G2) and is much more accurate.")


def field_widget(col: str, default, key: str):
    spec = C.SCHEMA[col]
    label = field_name(col)
    help_ = f"{spec['desc']}. Dataset column: {col}."
    if spec["type"] == "cat":
        opts = spec["values"]
        idx = opts.index(default) if default in opts else 0
        return st.selectbox(label, opts, index=idx, key=key, help=help_, format_func=lambda v, c=col: value_name(c, v))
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
