import plotly.express as px
import streamlit as st

from app_pages.ui import disclaimer, page_header, service_or_stop
from studentrisk import config as C

svc = service_or_stop()
m = svc.metrics
df = svc.data

page_header("🎓 Student Academic Performance & Risk Analysis",
            "AIE323 Data Mining - Project 3 · UCI Student Performance dataset (Cortez & Silva, 2008)")

st.markdown(
    "This app predicts a secondary-school student's **risk of failing** (High / Medium / Low) and their **final grade "
    "G3 (0-20)**, explains each prediction, and shows **behaviour groups** discovered by clustering. Every number "
    "on every page is computed by the trained models and mined patterns, not hard-coded.")
disclaimer()

c = st.columns(5)
c[0].metric("Records", f"{m['n_rows']:,}", help="395 Math + 649 Portuguese course records")
c[1].metric("Distinct students", f"{m['n_students']:,}", help="382 students appear in both subjects")
c[2].metric("Pass rate (G3 ≥ 10)", f"{df['passed'].mean():.1%}")
e = m["modes"]["early"]["best_classifier_test"]
mm = m["modes"]["midyear"]["best_classifier_test"]
c[3].metric("Early-warning macro-F1", f"{e['macro_f1']:.3f}",
            delta=f"+{e['macro_f1'] - m['modes']['early']['baseline_classifier_test']['macro_f1']:.3f} vs baseline")
c[4].metric("Mid-year macro-F1", f"{mm['macro_f1']:.3f}",
            delta=f"+{mm['macro_f1'] - m['modes']['midyear']['baseline_classifier_test']['macro_f1']:.3f} vs baseline")

left, right = st.columns([1, 1])
with left:
    st.subheader("Risk levels in the data")
    rc = df["risk_level"].value_counts().reindex(C.RISK_LABELS).reset_index()
    rc.columns = ["risk_level", "records"]
    fig = px.bar(rc, x="risk_level", y="records", color="risk_level", color_discrete_map=C.RISK_COLORS, text="records")
    fig.update_layout(showlegend=False, height=320, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("High = G3 0-9 (fails; the Portuguese pass mark is 10/20) · Medium = 10-13 · Low = 14-20. "
               "Thresholds follow the Erasmus grade conversion used by the dataset authors (F | D-C | B-A).")
with right:
    st.subheader("Final grade distribution by subject")
    fig = px.histogram(df, x="G3", color="subject", barmode="overlay", nbins=21, opacity=0.7)
    fig.add_vline(x=9.5, line_dash="dash", annotation_text="pass mark")
    fig.update_layout(height=320, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{(df.G3 == 0).sum()} records have G3 = 0, mostly students who dropped out or missed the final exam.")

st.subheader("What you can do here")
cols = st.columns(4)
items = [
    ("🎯 Single student", "Enter a profile, get risk probabilities, a predicted grade, a behaviour group and an explanation."),
    ("📁 Batch scoring", "Upload a CSV (UCI format), get validated predictions for every row and download them."),
    ("🔬 What-if", "Change study time, absences, support ... and see how the real model's prediction moves."),
    ("🤖 AI assistant", "Ask questions in plain English; answers are computed from the project data and models."),
]
for col, (t, d) in zip(cols, items):
    col.markdown(f"**{t}**  \n{d}")

with st.expander("How the models were built (summary)"):
    st.markdown(f"""
- **Data**: both course files combined ({m['n_rows']} records, a `subject` feature added). No missing values or exact duplicates.
- **Leakage prevention**: the 382 students present in both files are grouped by an identity key, so a student is
  never in both train ({m['n_train']}) and test ({m['n_test']}); all preprocessing is fitted inside a scikit-learn
  Pipeline on training folds only; model choice uses cross-validation, never the test set.
- **Two modes**: *early warning* (no grades - usable at the start of the year) and *mid-year* (adds G1, G2).
- **Classification**: baseline + Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, k-NN;
  tuned with grouped, stratified 5-fold GridSearchCV on macro-F1. Selected: **{m['modes']['early']['best_classifier']}**
  (early) and **{m['modes']['midyear']['best_classifier']}** (mid-year).
- **Regression (G3)**: baseline + Ridge, Random Forest, Gradient Boosting. Selected: **{m['modes']['early']['best_regressor']}** /
  **{m['modes']['midyear']['best_regressor']}**.
- **Clustering**: K-Means (k = {m['clustering']['k']}) on 17 behaviour features, compared with Ward hierarchical clustering.
""")
