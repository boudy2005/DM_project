import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from app_pages.ui import mode_selector, page_header, service_or_stop
from studentrisk import config as C

svc = service_or_stop()
page_header("📈 Model performance",
            "All numbers are from the saved training run: cross-validation on the training set, final scores on the held-out test set.")
mode = mode_selector()
m = svc.metrics["modes"][mode]
t = m["best_classifier_test"]
b = m["baseline_classifier_test"]

st.subheader(f"Risk classifier: {m['best_classifier']}")
k = st.columns(6)
k[0].metric("Macro-F1", f"{t['macro_f1']:.3f}", f"{t['macro_f1'] - b['macro_f1']:+.3f} vs baseline")
k[1].metric("Balanced accuracy", f"{t['balanced_accuracy']:.3f}", f"{t['balanced_accuracy'] - b['balanced_accuracy']:+.3f}")
k[2].metric("Accuracy", f"{t['accuracy']:.3f}")
k[3].metric("High-risk recall", f"{t['high_risk_recall']:.3f}", help="Share of truly failing students the model flags as High risk")
k[4].metric("High-risk precision", f"{t['high_risk_precision']:.3f}")
k[5].metric("ROC-AUC (OvR)", f"{t['roc_auc_ovr']:.3f}")

tabs = st.tabs(["Model comparison", "Confusion matrix", "ROC / PR curves", "Feature importance",
                "Feature selection", "Grade regression", "Error analysis"])
with tabs[0]:
    cv = pd.DataFrame(m["cv_classifiers"])
    fig = px.bar(cv.sort_values("macro_f1"), x="macro_f1", y="model", error_x="macro_f1_std", orientation="h",
                 title="5-fold grouped CV macro-F1 (default hyper-parameters)", text_auto=".3f")
    fig.update_layout(height=360)
    st.plotly_chart(fig, width="stretch")
    tuned = pd.DataFrame([{"model": r["model"], "best params": str(r["best_params"]),
                           "CV macro-F1": r["cv_macro_f1"], "CV High-risk recall": r["cv_high_risk_recall"],
                           "test macro-F1": r["test"]["macro_f1"], "test High recall": r["test"]["high_risk_recall"],
                           "test ROC-AUC": r["test"]["roc_auc_ovr"]} for r in m["tuned_classifiers"]])
    st.markdown("**After GridSearchCV tuning**")
    st.dataframe(tuned.round(3), hide_index=True, width="stretch")
    st.caption("Selection rule (training CV only): models within 0.01 macro-F1 of the best are treated as tied - "
               "smaller than the fold-to-fold std - and the tie is broken by High-risk recall, because missing a failing "
               "student is the costliest error. The test set was never used for choosing.")
with tabs[1]:
    cm = np.array(t["confusion_matrix"])
    norm = st.toggle("Normalise by true class", True)
    z = cm / cm.sum(axis=1, keepdims=True) if norm else cm
    fig = px.imshow(z, x=[f"pred {l}" for l in C.RISK_LABELS], y=[f"true {l}" for l in C.RISK_LABELS],
                    text_auto=".0%" if norm else "d", color_continuous_scale="Blues")
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame({"F1": t["per_class_f1"], "recall": t["per_class_recall"]}).round(3).T)
with tabs[2]:
    p = svc.test_predictions(mode)
    y_high = (p.risk_level == "High").astype(int)
    a, c = st.columns(2)
    fpr, tpr, _ = roc_curve(y_high, p.p_High)
    fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name="model"))
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
    fig.update_layout(title="ROC - High risk vs rest", xaxis_title="False-positive rate", yaxis_title="Recall", height=400)
    a.plotly_chart(fig, width="stretch")
    prec, rec, _ = precision_recall_curve(y_high, p.p_High)
    fig = go.Figure(go.Scatter(x=rec, y=prec, mode="lines"))
    fig.add_hline(y=y_high.mean(), line_dash="dash", annotation_text="random")
    fig.update_layout(title="Precision-Recall - High risk", xaxis_title="Recall", yaxis_title="Precision", height=400)
    c.plotly_chart(fig, width="stretch")
    st.caption("To trade precision for recall interactively, use the **threshold** tab of the What-if simulator.")
with tabs[3]:
    imp = svc.importance(mode, "cls").head(15)
    fig = px.bar(imp.iloc[::-1], x="importance", y="feature", error_x="std", orientation="h",
                 title="Permutation importance on the test set (drop in macro-F1 when a feature is shuffled)")
    fig.update_layout(height=480)
    st.plotly_chart(fig, width="stretch")
    st.caption("Importance = how much the model relies on a feature, not causation. Correlated features share importance.")
with tabs[4]:
    fs = svc.metrics["feature_selection_early"]
    st.markdown(f"Experiment run in **early-warning** mode with the tuned **{fs['model']}**; selectors are fitted inside "
                "each training fold.")
    fsd = pd.DataFrame(fs["results"])
    fig = px.bar(fsd.sort_values("macro_f1"), x="macro_f1", y="variant", error_x="macro_f1_std", orientation="h",
                 text="n_features", title="CV macro-F1 (bar label = number of features)")
    fig.update_layout(height=420, xaxis_range=[0.4, 0.62])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(fsd.round(3), hide_index=True, width="stretch")
with tabs[5]:
    r = m["best_regressor_test"]
    rb = m["baseline_regressor_test"]
    k = st.columns(5)
    k[0].metric("RMSE", f"{r['rmse']:.2f}", f"{r['rmse'] - rb['rmse']:+.2f} vs mean baseline", delta_color="inverse")
    k[1].metric("MAE", f"{r['mae']:.2f}")
    k[2].metric("R²", f"{r['r2']:.3f}")
    k[3].metric("Within ±2 points", f"{r['within_2_points']:.0%}")
    k[4].metric("Same risk category", f"{r['category_agreement']:.0%}")
    p = svc.test_predictions(mode)
    fig = px.scatter(p, x="G3", y="pred_G3", color="subject", opacity=0.7, title=f"{m['best_regressor']}: predicted vs actual G3")
    fig.add_shape(type="line", x0=0, y0=0, x1=20, y1=20, line=dict(dash="dash"))
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame([{"model": x["model"], "params": str(x["best_params"]), "CV RMSE": x["cv_rmse"],
                                "test RMSE": x["test"]["rmse"], "test R²": x["test"]["r2"]} for x in m["tuned_regressors"]]).round(3),
                 hide_index=True, width="stretch")
    st.caption("Points on the left edge (G3 = 0) are students who dropped out or skipped the exam - the main source of large errors.")
with tabs[6]:
    p = svc.test_predictions(mode)
    p["error_type"] = np.where(p.risk_level == p.pred_risk, "correct",
                               np.where((p.risk_level == "High") & (p.pred_risk != "High"), "missed High risk",
                                        np.where((p.risk_level != "High") & (p.pred_risk == "High"), "false alarm", "Medium/Low confusion")))
    st.dataframe(p.error_type.value_counts().rename("records"), width="stretch")
    full = p.merge(svc.data[["student_id", "subject", "failures", "absences", "higher", "studytime", "G1", "G2"]],
                   on=["student_id", "subject"], how="left")
    missed = full[full.error_type == "missed High risk"]
    st.markdown(f"**Missed High-risk records ({len(missed)})** - what do they look like?")
    st.dataframe(missed[["subject", "G3", "pred_risk", "p_High", "failures", "absences", "higher", "studytime", "G1", "G2"]]
                 .sort_values("G3").round(3), hide_index=True, width="stretch")
    if len(missed):
        st.caption(f"{(missed.G3 == 0).mean():.0%} of missed High-risk records have G3 = 0 (dropped out / absent from the exam), "
                   f"and {(missed.failures == 0).mean():.0%} have no past failures - profiles that look like average students "
                   "before the year starts.")
