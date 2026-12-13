import pandas as pd
import streamlit as st

from app_pages.ui import (card, contribution_chart, disclaimer, grade_ruler, mode_selector, page_header, proba_bar,
                          risk_badge, service_or_stop, show_chart, student_form)
from studentrisk import config as C
from studentrisk.validation import validate_single

svc = service_or_stop()
page_header("Single-student prediction",
            "Enter a student profile and run the trained models: risk level, predicted final grade, behaviour group and why.")
disclaimer(compact=True)

with card("setup", "1. Choose what the model may see"):
    mode = mode_selector()

with st.expander("Start from a profile", expanded=True):
    src = st.radio("Pre-fill the form with", ["A typical student (training median / mode)", "A real record from the test set"],
                   horizontal=True)
    if src.startswith("A real"):
        test = svc.data[svc.data.split == "test"].reset_index(drop=True)
        i = st.number_input("Test-set record #", 0, len(test) - 1, 7)
        st.caption(f"True final grade of this record: G3 = {test.loc[i, 'G3']} ({test.loc[i, 'risk_level']} risk)")
        defaults = test.loc[i, C.FEATURES_MIDYEAR].to_dict()
    else:
        defaults = svc.typical_student("midyear")
    if st.button("Apply pre-fill", icon=":material/input:"):
        # A new widget identity also replaces values held by the browser form.
        st.session_state["profile_version"] = st.session_state.get("profile_version", 0) + 1
        st.session_state["pf_defaults"] = defaults
defaults = st.session_state.get("pf_defaults", svc.typical_student(mode))
defaults = {**svc.typical_student(mode), **defaults}

st.subheader("2. Check the student's details", anchor=False)
with st.form("student"):
    record = student_form(mode, defaults, prefix=f"pf_{st.session_state.get('profile_version', 0)}")
    submitted = st.form_submit_button("Predict", type="primary", width="stretch", icon=":material/play_arrow:")

if not submitted:
    st.caption("The result and the reasons for it appear here after you press Predict.")
else:
    X, rep = validate_single(record, mode)
    if not rep.ok or rep.row_issues:
        st.error("Some inputs are invalid:")
        st.dataframe(rep.as_frame(), hide_index=True)
        st.stop()
    res = svc.predict(X, mode).iloc[0]
    rmse = svc.metrics["modes"][mode]["best_regressor_test"]["rmse"]
    low, high = max(0, res["predicted_G3"] - rmse), min(20, res["predicted_G3"] + rmse)

    st.subheader("3. Result", anchor=False)
    a, b = st.columns([1.35, 1])
    with a, card("result", height="stretch"):
        st.html(f"<div>Predicted risk level &nbsp; {risk_badge(res['risk_level'])}</div>")
        grade_ruler([(res["predicted_G3"], f"Estimated grade {res['predicted_G3']:.1f}")], spread=(low, high))
        st.caption("The marker is the grade model's estimate and the shading is its typical error. The risk level comes "
                   "from a separate classifier, so the two can disagree.")
    with b, card("probability", "How sure is the classifier?", height="stretch"):
        show_chart(proba_bar(res), height=230)

    c1, c2 = st.columns([1, 1.35])
    with c1:
        st.metric("Predicted final grade G3", f"{res['predicted_G3']:.1f} / 20",
                  help=f"Regression model ({svc.metrics['modes'][mode]['best_regressor']}). "
                       f"Typical error (test RMSE): ±{rmse:.1f} points.")
        st.caption(f"Typical error band (± test RMSE): {max(0, res['predicted_G3'] - rmse):.0f} to "
                   f"{min(20, res['predicted_G3'] + rmse):.0f}")
    with c2:
        st.metric("Behaviour group", res["cluster_name"])
        prof = svc.cluster_profiles.set_index("cluster").loc[int(res["cluster"])]
        st.caption(f"{prof['description'].capitalize()}. In this group {prof['high_risk_rate']:.0%} of records are High "
                   f"risk (mean G3 {prof['mean_G3']:.1f}). The group describes reported habits, not the person.")

    with card("why", "Why this prediction?"):
        tab1, tab2 = st.tabs(["Risk explanation", "Grade explanation"])
        with tab1:
            expl, sentence = svc.explain(X, mode, "high_risk")
            st.markdown(sentence)
            if not expl.empty:
                show_chart(contribution_chart(expl, "high_risk"))
        with tab2:
            expl_g, sentence_g = svc.explain(X, mode, "grade")
            st.markdown(sentence_g)
            if not expl_g.empty:
                show_chart(contribution_chart(expl_g, "grade"))
        st.caption("Method: each input is reset to a typical training value and the change in the model output is measured "
                   "(model-agnostic perturbation). Red bars raise the risk or lower the grade, blue bars do the opposite. "
                   "These describe the model's behaviour, not causes.")
    if mode == "early" and res["risk_level"] != "Low":
        st.info("Once both period grades (G1 and G2) are known, switch to **mid-year mode**. It is far more accurate "
                f"(test macro-F1 {svc.metrics['modes']['midyear']['best_classifier_test']['macro_f1']:.2f} vs "
                f"{svc.metrics['modes']['early']['best_classifier_test']['macro_f1']:.2f}).",
                icon=":material/lightbulb:")
