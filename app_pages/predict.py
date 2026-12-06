import pandas as pd
import streamlit as st

from app_pages.ui import (contribution_chart, disclaimer, mode_selector, page_header, proba_bar, risk_badge,
                          service_or_stop, student_form)
from studentrisk import config as C
from studentrisk.validation import validate_single

svc = service_or_stop()
page_header("🎯 Single-student prediction",
            "Enter a student profile and run the trained models: risk level, predicted final grade, behaviour group and why.")
disclaimer(compact=True)

mode = mode_selector()

with st.expander("Start from ...", expanded=False):
    src = st.radio("Pre-fill the form with", ["A typical student (training median / mode)", "A real record from the test set"],
                   horizontal=True)
    if src.startswith("A real"):
        test = svc.data[svc.data.split == "test"].reset_index(drop=True)
        i = st.number_input("Test-set record #", 0, len(test) - 1, 0)
        st.caption(f"True final grade of this record: G3 = {test.loc[i, 'G3']} ({test.loc[i, 'risk_level']} risk)")
        defaults = test.loc[i, C.MODES[mode]["features"]].to_dict()
    else:
        defaults = svc.typical_student(mode)
    if st.button("Apply pre-fill"):
        for k in list(st.session_state):
            if k.startswith("pf_"):
                del st.session_state[k]
        st.session_state["pf_defaults"] = defaults
defaults = st.session_state.get("pf_defaults", svc.typical_student(mode))
defaults = {**svc.typical_student(mode), **defaults}

with st.form("student"):
    record = student_form(mode, defaults, prefix="pf")
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    X, rep = validate_single(record, mode)
    if not rep.ok or rep.row_issues:
        st.error("Some inputs are invalid:")
        st.dataframe(rep.as_frame(), hide_index=True)
        st.stop()
    res = svc.predict(X, mode).iloc[0]
    st.divider()
    a, b, c = st.columns([1.2, 1, 1])
    with a:
        st.markdown(f"### Predicted: {risk_badge(res['risk_level'])}", unsafe_allow_html=True)
        st.plotly_chart(proba_bar(res), width="stretch")
    with b:
        st.metric("Predicted final grade G3", f"{res['predicted_G3']:.1f} / 20",
                  help=f"Regression model ({svc.metrics['modes'][mode]['best_regressor']}). "
                       f"Typical error (test RMSE): ±{svc.metrics['modes'][mode]['best_regressor_test']['rmse']:.1f} points.")
        rmse = svc.metrics["modes"][mode]["best_regressor_test"]["rmse"]
        st.caption(f"Plausible range ≈ {max(0, res['predicted_G3'] - rmse):.0f} - {min(20, res['predicted_G3'] + rmse):.0f}")
    with c:
        st.metric("Behaviour group", res["cluster_name"])
        prof = svc.cluster_profiles.set_index("cluster").loc[int(res["cluster"])]
        st.caption(f"{prof['description']}. In this group {prof['high_risk_rate']:.0%} of records are High risk "
                   f"(mean G3 {prof['mean_G3']:.1f}).")

    st.subheader("Why this prediction?")
    tab1, tab2 = st.tabs(["Risk explanation", "Grade explanation"])
    with tab1:
        expl, sentence = svc.explain(X, mode, "high_risk")
        st.markdown(sentence)
        if not expl.empty:
            st.plotly_chart(contribution_chart(expl, "high_risk"), width="stretch")
    with tab2:
        expl_g, sentence_g = svc.explain(X, mode, "grade")
        st.markdown(sentence_g)
        if not expl_g.empty:
            st.plotly_chart(contribution_chart(expl_g, "grade"), width="stretch")
    st.caption("Method: each input is reset to a typical training value and the change in the model output is measured "
               "(model-agnostic perturbation). Red bars raise the risk / lower the grade, teal bars do the opposite. "
               "These describe the model's behaviour, not causes.")
    if mode == "early" and res["risk_level"] != "Low":
        st.info("Tip: once first-period grades (G1/G2) are known, switch to **mid-year mode** - it is far more accurate "
                f"(test macro-F1 {svc.metrics['modes']['midyear']['best_classifier_test']['macro_f1']:.2f} vs "
                f"{svc.metrics['modes']['early']['best_classifier_test']['macro_f1']:.2f}).")
