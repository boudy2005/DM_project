import plotly.express as px
import streamlit as st

from app_pages.ui import FIELD_LABELS, card, disclaimer, mode_selector, page_header, service_or_stop, show_chart
from studentrisk import config as C
from studentrisk.validation import clean_and_validate, read_csv_flexible, scored_frame, grade_metrics

svc = service_or_stop()
page_header("Batch CSV scoring",
            "Upload many student records at once. Every row is validated, scored by the trained pipeline and explained in aggregate.")
disclaimer(compact=True)

with card("setup", "1. Choose what the model may see"):
    mode = mode_selector()
feats = C.MODES[mode]["features"]

with st.expander("File format and template", expanded=False, icon=":material/description:"):
    st.markdown(
        f"- Comma- or semicolon-separated (the original UCI `student-mat.csv` / `student-por.csv` files work as-is).\n"
        f"- Required columns for this mode ({len(feats)}): `{'`, `'.join(feats)}`.\n"
        "- If `subject` is missing, choose Math or Portuguese before scoring. Extra columns (e.g. G3) are ignored for scoring; "
        "if a `G3` column is present, the app also compares predictions with it.\n"
        "- Invalid rows are skipped and listed with the reason; nothing is silently guessed.")
    sample = svc.data[svc.data.split == "test"].head(25)[feats + ["G3"]]
    st.download_button("Download a 25-row sample CSV (real test-set records)", sample.to_csv(index=False),
                       "sample_students.csv", "text/csv", icon=":material/download:")
    sch = C.SCHEMA
    st.dataframe([{"column": c, "allowed": ", ".join(sch[c]["values"]) if sch[c]["type"] == "cat"
                   else f"{sch[c]['min']} - {sch[c]['max']} (integer)", "meaning": sch[c]["desc"]} for c in feats],
                 hide_index=True, width="stretch")

with card("upload", "2. Add your records"):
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
    st.info("No file yet. Upload a CSV, or tick the box to try the held-out test records.", icon=":material/upload_file:")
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
out = scored_frame(df_in, res)

st.subheader("3. Scored records", anchor=False)
st.success(f"Scored {len(out)} of {len(df_in)} rows with the {C.MODES[mode]['label']} models.", icon=":material/check_circle:")
k = st.columns(4)
for i, lab in enumerate(C.RISK_LABELS):
    k[i].metric(f"Predicted {lab} risk", int((out.predicted_risk == lab).sum()))
k[3].metric("Mean predicted G3", f"{out.predicted_G3.mean():.1f}")

c1, c2 = st.columns(2)
with c1, card("dist", "Probability of High risk", "How many records fall at each probability.", height="stretch"):
    fig = px.histogram(out, x="pred_p_High", nbins=20, labels={"pred_p_High": "P(High risk)"})
    fig.update_layout(xaxis_tickformat=".0%", yaxis_title="Records", bargap=.08)
    show_chart(fig, height=320)
with c2, card("bygroup", "Predicted risk by behaviour group", "Number of records.", height="stretch"):
    g = out.groupby(["behaviour_group", "predicted_risk"]).size().rename("n").reset_index()
    fig = px.bar(g, x="n", y="behaviour_group", color="predicted_risk", orientation="h",
                 color_discrete_map=C.RISK_COLORS, category_orders={"predicted_risk": C.RISK_LABELS},
                 labels={"n": "Records", "behaviour_group": "", "predicted_risk": "Predicted risk"})
    show_chart(fig, height=320)

held_out = up is None and use_sample
if "G3" in out:
    st.subheader("Held-out test set evaluation" if held_out else "Comparison with the grades in your file")
    st.caption("These 209 records were never used to train or choose the models." if held_out else
               "This compares predictions with the G3 values in your file. It is not an independent test result: rows "
               "taken from the original Math or Portuguese files may have been used to train the models.")
    n, accuracy, mae = grade_metrics(out)
    if n < len(out):
        st.warning(f"Excluded {len(out) - n} missing or invalid G3 value(s) from evaluation. "
                   "Grades must be whole numbers from 0 to 20. Predictions are unaffected.")
    if n:
        st.info(f"Compared with {n} valid final grades. Risk accuracy **{accuracy:.1%}** · "
                f"Grade MAE **{mae:.2f}** points.")
    else:
        st.warning("Actual-grade evaluation is not available: no row has a valid G3. The predictions above are complete.")
else:
    st.caption("Predictions only. To compare them with real results, add a G3 column with the actual final grades.")

with card("results", "Results, highest probability of High risk first"):
    show = out.sort_values("pred_p_High", ascending=False)
    columns = {name: FIELD_LABELS[name] for name in feats if name in FIELD_LABELS}
    columns.update({"row": "Row", "predicted_risk": "Predicted risk", "predicted_G3": "Predicted G3",
                    "behaviour_group": "Behaviour group",
                    "pred_p_High": st.column_config.ProgressColumn("P(High)", format="percent", min_value=0, max_value=1),
                    "pred_p_Medium": st.column_config.NumberColumn("P(Medium)", format="percent"),
                    "pred_p_Low": st.column_config.NumberColumn("P(Low)", format="percent")})
    front = ["row", "predicted_risk", "pred_p_High", "predicted_G3", "behaviour_group"]
    st.dataframe(show, hide_index=True, width="stretch", column_config=columns,
                 column_order=front + [c for c in show.columns if c not in front])
    st.download_button("Download scored CSV", show.to_csv(index=False), "scored_students.csv", "text/csv",
                       type="primary", icon=":material/download:")
