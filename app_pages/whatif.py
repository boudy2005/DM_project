import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui import field_widget, mode_selector, page_header, risk_badge, service_or_stop
from studentrisk import config as C
from studentrisk.validation import validate_single

svc = service_or_stop()
page_header("🔬 What-if simulator",
            "Change inputs or analysis settings and re-run the real trained models to compare original vs modified results.")
st.warning("**Model predictions do not establish causation.** The simulator shows how the *model's estimate* responds when "
           "an input changes while everything else is held fixed. In reality, changing one habit usually changes others, "
           "and the model only learned associations from 1,044 historical records.", icon="⚠️")

mode = mode_selector()
feats = C.MODES[mode]["features"]
ACTIONABLE = ["studytime", "absences", "failures", "goout", "freetime", "Dalc", "Walc", "schoolsup", "famsup",
              "paid", "activities", "higher", "internet", "romantic", "health"] + (["G1", "G2"] if mode == "midyear" else [])

SCENARIOS = {
    "A. Disengaged student changes habits": {
        "base": {"studytime": 1, "failures": 2, "absences": 16, "higher": "no", "goout": 5, "Walc": 4, "Dalc": 2},
        "changes": {"studytime": 3, "absences": 2, "higher": "yes"},
        "story": "A student with past failures, many absences and no university plans starts studying 5-10 h/week, "
                 "attends regularly and decides to aim for higher education."},
    "B. Cutting absences only": {
        "base": {"absences": 30},
        "changes": {"absences": 0},
        "story": "A typical student, except for 30 absences, reduces absences to zero. Everything else stays the same."},
    "C. Adding school support": {
        "base": {"failures": 1, "studytime": 1},
        "changes": {"schoolsup": "yes", "paid": "yes", "studytime": 2},
        "story": "A student with one past failure receives extra school support and paid classes and studies a bit more."},
    "D. Weekend social life": {
        "base": {},
        "changes": {"goout": 5, "Walc": 5, "Dalc": 3},
        "story": "A typical student starts going out much more with heavy weekend alcohol consumption."},
    "E. Mid-year: second-period grade drops": {
        "base": {"G1": 12, "G2": 12},
        "changes": {"G2": 7},
        "story": "Mid-year mode only: a student with 12/20 in both periods drops to 7/20 in the second period.",
        "midyear": True},
}

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Individual what-if", "Guided scenarios", "Sensitivity curve",
                                         "Group intervention", "Decision threshold"])


def compare_view(base: dict, changes: dict, key: str):
    X, rep = validate_single({**base, **changes}, mode)
    if rep.row_issues or not rep.ok:
        st.error("Invalid inputs: " + "; ".join(f"{i['column']} {i['problem']}" for i in rep.row_issues))
        return None
    res = svc.what_if(base, changes, mode)
    o, mo = res["original"], res["modified"]
    a, b = st.columns(2)
    for col, r, title in [(a, o, "Original"), (b, mo, "Modified")]:
        with col:
            st.markdown(f"**{title}** &nbsp; {risk_badge(r['risk_level'])}", unsafe_allow_html=True)
            st.metric("Predicted G3", f"{r['predicted_G3']:.1f}",
                      None if title == "Original" else f"{r['predicted_G3'] - o['predicted_G3']:+.1f}")
            st.caption(f"Behaviour group: {r['cluster_name']}")
    long = pd.DataFrame([{"version": v, "risk": l, "probability": r[f"p_{l}"]}
                         for v, r in [("Original", o), ("Modified", mo)] for l in C.RISK_LABELS])
    fig = px.bar(long, x="risk", y="probability", color="version", barmode="group", text_auto=".0%",
                 color_discrete_sequence=["#9aa5b1", "#2b59c3"], category_orders={"risk": C.RISK_LABELS})
    fig.update_layout(yaxis_tickformat=".0%", height=330, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch", key=f"cmp_{key}")
    d = mo["p_High"] - o["p_High"]
    changed = ", ".join(f"{k}: {v[0]} → {v[1]}" for k, v in res["changes"].items()) or "nothing"
    st.markdown(f"**Changed:** {changed}. P(High risk) {o['p_High']:.0%} → **{mo['p_High']:.0%}** ({d:+.0%} points); "
                f"predicted grade {o['predicted_G3']:.1f} → **{mo['predicted_G3']:.1f}**.")
    return res


with tab1:
    st.markdown("Pick a starting student, then move the sliders. Every change re-runs the deployed classifier, regressor and clusterer.")
    src = st.radio("Starting student", ["Typical student", "Real test-set record"], horizontal=True, key="wi_src")
    if src == "Typical student":
        base = svc.typical_student(mode)
    else:
        test = svc.data[svc.data.split == "test"].reset_index(drop=True)
        i = st.number_input("Test-set record #", 0, len(test) - 1, 7, key="wi_idx")
        base = {k: (int(v) if C.SCHEMA[k]["type"] == "int" else v) for k, v in test.loc[i, feats].to_dict().items()}
        st.caption(f"This record's real outcome: G3 = {test.loc[i, 'G3']} ({test.loc[i, 'risk_level']} risk).")
    st.markdown("**Modify actionable inputs**")
    grid = st.columns(4)
    modified = {}
    for j, f in enumerate(ACTIONABLE):
        with grid[j % 4]:
            modified[f] = field_widget(f, base[f], key=f"wi_{src}_{mode}_{f}")
    changes = {k: v for k, v in modified.items() if str(v) != str(base[k])}
    st.divider()
    compare_view(base, changes, "ind")

with tab2:
    st.markdown("Pre-defined scenarios used in our demonstration. Each starts from the **typical training student** with the "
                "listed overrides and then applies the change.")
    for name, sc in SCENARIOS.items():
        if sc.get("midyear") and mode != "midyear":
            continue
        with st.expander(name, expanded=name.startswith("A")):
            st.markdown(f"_{sc['story']}_")
            base = {**svc.typical_student(mode), **sc["base"]}
            st.caption("Base overrides: " + (", ".join(f"{k}={v}" for k, v in sc["base"].items()) or "none")
                       + " · Change: " + ", ".join(f"{k}={v}" for k, v in sc["changes"].items()))
            compare_view(base, sc["changes"], name[:1])
    if mode == "early":
        st.caption("Switch to mid-year mode to see scenario E (grade drop).")

with tab3:
    st.markdown("Hold a student fixed and sweep **one** input across its full valid range.")
    c1, c2 = st.columns([1, 2])
    feat = c1.selectbox("Input to vary", [f for f in ACTIONABLE + ["age", "Medu", "Fedu", "traveltime", "famrel"] if f in feats])
    base = svc.typical_student(mode)
    sw = svc.sweep(base, feat, mode)
    long = sw.melt(id_vars=[feat], value_vars=[f"p_{l}" for l in C.RISK_LABELS], var_name="risk", value_name="probability")
    long["risk"] = long["risk"].str[2:]
    fig = px.line(long, x=feat, y="probability", color="risk", markers=True, color_discrete_map=C.RISK_COLORS)
    fig.add_vline(x=base[feat] if C.SCHEMA[feat]["type"] != "cat" else C.SCHEMA[feat]["values"].index(base[feat]),
                  line_dash="dot", annotation_text="typical")
    fig.update_layout(yaxis_tickformat=".0%", height=380, title=f"Risk probabilities vs {feat} (typical student)")
    c2.plotly_chart(fig, width="stretch")
    fig = px.line(sw, x=feat, y="predicted_G3", markers=True, title=f"Predicted G3 vs {feat}")
    fig.update_layout(height=300)
    c2.plotly_chart(fig, width="stretch")
    c1.dataframe(sw[[feat, "p_High", "risk_level", "predicted_G3"]].round(3), hide_index=True)

with tab4:
    st.markdown("Apply one change to a **group of real students** and see how the model's predicted risk mix for that group shifts.")
    c1, c2, c3 = st.columns(3)
    who = c1.selectbox("Target group", ["Students who study < 2 h/week (studytime = 1)", "Students with > 10 absences",
                                        "Students with past failures", "Students who do not want higher education",
                                        "All students"])
    action = c2.selectbox("Change applied", ["studytime +1 level (max 4)", "absences halved", "absences set to 0",
                                             "school support = yes", "weekend alcohol -2 (min 1)", "higher = yes"])
    d = svc.data
    masks = {
        "Students who study < 2 h/week (studytime = 1)": d.studytime == 1,
        "Students with > 10 absences": d.absences > 10,
        "Students with past failures": d.failures > 0,
        "Students who do not want higher education": d.higher == "no",
        "All students": pd.Series(True, index=d.index),
    }
    fns = {
        "studytime +1 level (max 4)": lambda X: X.assign(studytime=np.minimum(X.studytime + 1, 4)),
        "absences halved": lambda X: X.assign(absences=(X.absences // 2)),
        "absences set to 0": lambda X: X.assign(absences=0),
        "school support = yes": lambda X: X.assign(schoolsup="yes"),
        "weekend alcohol -2 (min 1)": lambda X: X.assign(Walc=np.maximum(X.Walc - 2, 1)),
        "higher = yes": lambda X: X.assign(higher="yes"),
    }
    sub = d[masks[who]]
    r = svc.population_what_if(fns[action], mode, subset=sub)
    c3.metric("Students in group", r["n"])
    c3.metric("Mean P(High risk)", f"{r['mean_p_high_after']:.1%}", f"{r['mean_p_high_after'] - r['mean_p_high_before']:+.1%}",
              delta_color="inverse")
    c3.metric("Mean predicted G3", f"{r['mean_G3_after']:.2f}", f"{r['mean_G3_after'] - r['mean_G3_before']:+.2f}")
    long = pd.DataFrame([{"when": w, "risk": l, "students": r[w][l]} for w in ["before", "after"] for l in C.RISK_LABELS])
    fig = px.bar(long, x="risk", y="students", color="when", barmode="group", text_auto=True,
                 color_discrete_sequence=["#9aa5b1", "#2b59c3"], category_orders={"risk": C.RISK_LABELS})
    fig.update_layout(height=360, title=f"Predicted risk levels: {who.lower()} - {action}")
    st.plotly_chart(fig, width="stretch")
    st.caption("If a change already holds for some students (e.g. support = yes), they are unaffected. "
               "This estimates the model's response, not the real effect of a policy - that would need an experiment.")

with tab5:
    st.markdown("**Analysis setting:** by default a student is labelled with the most probable class. A school may prefer "
                "to flag a student as High risk at a *lower* probability to miss fewer failing students, at the cost of more "
                "false alarms. Move the threshold to see the trade-off on the **209 held-out test records**.")
    p = svc.test_predictions(mode)
    y = (p.risk_level == "High").to_numpy()
    th = st.slider("Flag as High risk when P(High) ≥", 0.05, 0.95, 0.30, 0.05)
    default_flag = (p.pred_risk == "High").to_numpy()
    new_flag = (p.p_High >= th).to_numpy()

    def stats(flag):
        tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
        fn = int((~flag & y).sum())
        return {"flagged": int(flag.sum()), "caught (TP)": tp, "missed (FN)": fn, "false alarms (FP)": fp,
                "recall": tp / max(y.sum(), 1), "precision": tp / max(flag.sum(), 1),
                "false-alarm rate": fp / max((~y).sum(), 1)}

    s0, s1 = stats(default_flag), stats(new_flag)
    st.dataframe(pd.DataFrame({"Original (most-probable class)": s0, f"Modified (threshold {th:.2f})": s1}).T.round(3),
                 width="stretch")
    ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
    curve = pd.DataFrame([{**stats((p.p_High >= t).to_numpy()), "threshold": t} for t in ths])
    fig = px.line(curve, x="threshold", y=["recall", "precision", "false-alarm rate"], markers=True)
    fig.add_vline(x=th, line_dash="dot")
    fig.update_layout(height=380, yaxis_tickformat=".0%", title="High-risk flag: recall vs precision vs false alarms")
    st.plotly_chart(fig, width="stretch")
