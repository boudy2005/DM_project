"""Overview of the cohort and both prediction settings."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui import card, service_or_stop, show_chart
from studentrisk import config as C

svc = service_or_stop()
m, df = svc.metrics, svc.data
early = m["modes"]["early"]["best_classifier_test"]
mid = m["modes"]["midyear"]["best_classifier_test"]
flagged = df.risk_level.eq("High").sum()


def found_row(label, result):
    caught, total = result["confusion_matrix"][0][0], sum(result["confusion_matrix"][0])
    cells = "".join('<i class="caught"></i>' if i < caught else '<i></i>' for i in range(total))
    return (f'<div class="ledger-row"><div><span>{label}</span><strong>{caught}<small> / {total}</small></strong></div>'
            f'<div class="ledger-grid" aria-hidden="true">{cells}</div></div>')


st.html(f"""
<section class="overview">
  <div class="overview-copy">
    <p class="overview-context">AIE323 project · Student Performance dataset</p>
    <h1>How early can we<br class="desktop-break"> spot a failing grade?</h1>
    <p>Explore {len(df):,} course records from two Portuguese schools and compare predictions before and after the two period grades.</p>
    <div class="cohort-note"><b>{flagged:,}</b><span>course records finished<br> below the pass mark of 10/20</span></div>
  </div>
  <div class="ledger" aria-label="Failing test records identified with and without period grades">
    <h2>Failing records identified</h2>
    <p class="ledger-intro">The same {sum(early["confusion_matrix"][0])} failing records in both tests.</p>
    {found_row("Without period grades", early)}
    {found_row("With G1 and G2", mid)}
    <div class="ledger-key"><span><i class="caught"></i> Identified</span><span><i></i> Missed</span></div>
  </div>
</section>""")

with st.container(key="overview_links"):
    predict, explore = st.columns([1, 1], gap="small")
    with predict:
        st.page_link("app_pages/predict.py", label="Predict a grade", icon=":material/person_search:")
    with explore:
        st.page_link("app_pages/explore.py", label="Explore the data", icon=":material/query_stats:")

with st.container(key="overview_stats"):
    c = st.columns(4)
    c[0].metric("Course records", f"{len(df):,}", help="395 Math and 649 Portuguese records.")
    c[1].metric("Pass rate", f"{df.passed.mean():.1%}")
    c[2].metric("Macro-F1 without grades", f"{early['macro_f1']:.3f}", help="The date of the recorded absence total is unknown.")
    c[3].metric("Macro-F1 with G1 and G2", f"{mid['macro_f1']:.3f}", help="Available after both period grades are known.")

left, right = st.columns([.9, 1.25])
with left, card("risk", "Risk by final grade", "Medium and low risk are both passing grades.", height="stretch"):
    counts = df.risk_level.value_counts().reindex(C.RISK_LABELS)
    labels = ["High · 0–9", "Medium · 10–13", "Low · 14–20"]
    fig = go.Figure(go.Bar(y=labels, x=counts, orientation="h",
                           marker_color=[C.RISK_COLORS[r] for r in C.RISK_LABELS],
                           text=[f"{n}  ·  {n/len(df):.1%}" for n in counts],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{x} course records<extra></extra>"))
    fig.update_layout(bargap=.42, xaxis=dict(range=[0, counts.max()*1.55], visible=False),
                      yaxis=dict(autorange="reversed", showgrid=False))
    show_chart(fig, height=270)
with right, card("subjects", "Final grades by subject", "The dotted line is the pass mark.", height="stretch"):
    fig = px.histogram(df, x="G3", color="subject", barmode="overlay", opacity=.75,
                       color_discrete_sequence=["#5B41A1", "#3F8185"], labels={"G3": "Final grade", "subject": ""})
    fig.update_traces(xbins=dict(start=-.5, end=20.5, size=1))
    fig.add_vline(x=9.5, line_dash="dot", line_color=C.RISK_COLORS["High"])
    fig.update_layout(bargap=.09, yaxis_title="Records", xaxis=dict(dtick=2))
    show_chart(fig, height=270)

st.subheader("What stands out in the data", anchor=False)
passing = df.groupby("failures").passed.mean()
plans = df.groupby("higher").passed.mean()
failing = 1 - df.groupby("subject").passed.mean()
insights = [
    (f"{passing.loc[0]:.0%} → {passing.loc[1]:.0%}", "Pass rate with no prior failure, then with one."),
    (f"{plans.loc['yes']:.0%} vs {plans.loc['no']:.0%}", "Pass rate with and without plans for higher education."),
    (f"{failing.loc['Math']:.0%} vs {failing.loc['Portuguese']:.0%}", "Share failing in Mathematics and in Portuguese."),
]
for i, (col, (number, text)) in enumerate(zip(st.columns(3), insights)):
    with col, card(f"insight{i}", height="stretch"):
        st.html(f'<div class="insight"><b>{number}</b><span>{text}</span></div>')
st.caption("Historical associations in this sample. They cannot establish the effect of an intervention, and the "
           "estimates are not definitive judgments.")

st.subheader("Where to go next", anchor=False)
actions = [("predict", "Predict a grade", "person_search", "One student, with the reasons behind the estimate."),
           ("batch", "Score a CSV", "upload_file", "A whole class at once, with a downloadable result."),
           ("whatif", "Compare scenarios", "tune", "Change inputs and see how the model responds."),
           ("assistant_page", "Ask the assistant", "forum", "Questions answered from the project's own data.")]
for col, (name, label, icon, text) in zip(st.columns(4), actions):
    with col, card(f"go_{name}", height="stretch"):
        st.page_link(f"app_pages/{name}.py", label=f"**{label}**", icon=f":material/{icon}:")
        st.caption(text)

with st.expander("Data source and evaluation protocol"):
    st.markdown(f"""
The [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance)
contains two courses in two Portuguese schools. It has no student identifier. Thirteen demographic and family
answers give **{m['n_students']} profile keys**, which are not verified identities: different people can share one.
Each key stays in one split ({m['n_train']} training and {m['n_test']} test records).
Preprocessing and model selection use grouped training folds. Early warning excludes grades but uses total recorded
absences, whose timing is unknown. The mid-year setting requires both period grades. Neither uses the final grade as input.

[Project repository](https://github.com/boudy2005/DM_project) · Cortez & Silva (2008) · CC BY 4.0
""")
