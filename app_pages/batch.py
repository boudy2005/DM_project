import plotly.express as px
import streamlit as st

from app_pages.ui import disclaimer, mode_selector, page_header, service_or_stop
from studentrisk import config as C
from studentrisk.validation import clean_and_validate, read_csv_flexible

svc = service_or_stop()
page_header("📁 Batch CSV scoring",
            "Upload many student records at once. Every row is validated, scored by the trained pipeline and explained in aggregate.")
disclaimer(compact=True)

mode = mode_selector()
feats = C.MODES[mode]["features"]

with st.expander("File format & template", expanded=False):
    st.markdown(
        f"- Comma- or semicolon-separated (the original UCI `student-mat.csv` / `student-por.csv` files work as-is).\n"
        f"- Required columns for this mode ({len(feats)}): `{'`, `'.join(feats)}`.\n"
        "- If `subject` is missing, rows are scored as Portuguese. Extra columns (e.g. G3) are ignored for scoring; "
        "if a `G3` column is present, the app also compares predictions with it.\n"
        "- Invalid rows are skipped and listed with the reason; nothing is silently guessed.")
    sample = svc.data[svc.data.split == "test"].head(25)[feats + ["G3"]]
    st.download_button("Download a 25-row sample CSV (real test-set records)", sample.to_csv(index=False),
                       "sample_students.csv", "text/csv")
    sch = C.SCHEMA
    st.dataframe([{"column": c, "allowed": ", ".join(sch[c]["values"]) if sch[c]["type"] == "cat"
                   else f"{sch[c]['min']} - {sch[c]['max']} (integer)", "meaning": sch[c]["desc"]} for c in feats],
                 hide_index=True, width="stretch")

up = st.file_uploader("Upload CSV", type=["csv", "txt"])
use_sample = st.checkbox("...or use the 209 held-out test-set records as a demo file")

raw = None
if up is not None:
    if up.size > 5_000_000:
        st.error("File is larger than 5 MB. Please split it.")
        st.stop()
    raw = up.getvalue()
elif use_sample:
    raw = svc.data[svc.data.split == "test"][feats + ["G3"]].to_csv(index=False).encode()

if raw is None:
    st.stop()

try:
    df_in = read_csv_flexible(raw)
except Exception as e:  # malformed file
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

default_subject = "Portuguese"
if "subject" not in [str(c).strip() for c in df_in.columns]:
    guess = "Math" if (up is not None and "mat" in up.name.lower()) else "Portuguese"
    default_subject = st.radio("This file has no `subject` column - which course are these records from?",
                               ["Math", "Portuguese"], index=["Math", "Portuguese"].index(guess), horizontal=True)
X, rep = clean_and_validate(df_in, mode, default_subject=default_subject)
for w in rep.warnings:
    st.warning(w)
if rep.row_issues:
    st.error(f"{len(set(i['row'] for i in rep.row_issues))} row(s) have invalid values and were skipped.")
    st.dataframe(rep.as_frame(), hide_index=True, width="stretch")
if not rep.ok:
    for e in rep.errors:
        st.error(e)
    st.stop()

res = svc.predict(X, mode)
out = df_in.loc[X.index].copy()
out.insert(0, "row", X.index + 1)
names = {"risk_level": "predicted_risk", "p_High": "pred_p_High", "p_Medium": "pred_p_Medium",
         "p_Low": "pred_p_Low", "predicted_G3": "pred_predicted_G3", "cluster_name": "behaviour_group"}
for src_col, dst_col in names.items():
    out[dst_col] = res[src_col].values

st.success(f"Scored {len(out)} of {len(df_in)} rows with the {C.MODES[mode]['label']} models.")
k = st.columns(4)
for i, lab in enumerate(C.RISK_LABELS):
    k[i].metric(f"Predicted {lab} risk", int((out.predicted_risk == lab).sum()))
k[3].metric("Mean predicted G3", f"{out.pred_predicted_G3.mean():.1f}")

c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(out, x="pred_p_High", nbins=20, title="Distribution of P(High risk)")
    fig.update_layout(xaxis_tickformat=".0%", height=320)
    st.plotly_chart(fig, width="stretch")
with c2:
    g = out.groupby(["behaviour_group", "predicted_risk"]).size().rename("n").reset_index()
    fig = px.bar(g, x="n", y="behaviour_group", color="predicted_risk", orientation="h",
                 color_discrete_map=C.RISK_COLORS, title="Predicted risk by behaviour group",
                 category_orders={"predicted_risk": C.RISK_LABELS})
    fig.update_layout(height=320)
    st.plotly_chart(fig, width="stretch")

if "G3" in df_in.columns:
    from studentrisk.data import risk_level

    true = risk_level(df_in.loc[X.index, "G3"].astype(float)).values
    acc = (true == out.predicted_risk.values).mean()
    st.info(f"This file contains true G3 values: predicted risk matches the true category for **{acc:.1%}** of rows; "
            f"grade MAE = {abs(out.pred_predicted_G3 - df_in.loc[X.index, 'G3']).mean():.2f} points.")

st.subheader("Results (sorted by P(High risk))")
show = out.sort_values("pred_p_High", ascending=False)
st.dataframe(show, hide_index=True, width="stretch",
             column_config={"pred_p_High": st.column_config.ProgressColumn("P(High)", format="percent", min_value=0, max_value=1)})
st.download_button("⬇️ Download scored CSV", show.to_csv(index=False), "scored_students.csv", "text/csv", type="primary")
