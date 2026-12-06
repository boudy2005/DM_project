import plotly.express as px
import streamlit as st

from app_pages.ui import page_header, service_or_stop
from studentrisk import config as C

svc = service_or_stop()
df = svc.data.copy()

page_header("📊 Explore the data", "Interactive views of the 1,044 records - filter, group and compare.")

with st.sidebar:
    st.subheader("Filters")
    subj = st.multiselect("Subject", ["Math", "Portuguese"], default=["Math", "Portuguese"])
    school = st.multiselect("School", ["GP", "MS"], default=["GP", "MS"])
    sex = st.multiselect("Sex", ["F", "M"], default=["F", "M"])
d = df[df.subject.isin(subj) & df.school.isin(school) & df.sex.isin(sex)]
if d.empty:
    st.info("No records match the filters.")
    st.stop()
st.caption(f"{len(d)} records selected · mean G3 {d.G3.mean():.2f} · pass rate {d.passed.mean():.1%} · "
           f"High risk {(d.risk_level == 'High').mean():.1%}")

groupable = ["studytime", "failures", "higher", "schoolsup", "famsup", "paid", "internet", "romantic", "goout",
             "Dalc", "Walc", "freetime", "health", "famrel", "Medu", "Fedu", "Mjob", "Fjob", "traveltime",
             "address", "famsize", "Pstatus", "guardian", "reason", "activities", "nursery", "age", "sex",
             "school", "subject", "cluster_name"]

t1, t2, t3, t4 = st.tabs(["Grade by attribute", "Risk mix by attribute", "Two-attribute heatmap", "Correlations"])
with t1:
    col = st.selectbox("Attribute", groupable, key="g1",
                       format_func=lambda c: f"{c} - {C.SCHEMA[c]['desc']}" if c in C.SCHEMA else c)
    fig = px.box(d.sort_values(col), x=col, y="G3", color=col, points="outliers")
    fig.add_hline(y=9.5, line_dash="dash", annotation_text="pass mark")
    fig.update_layout(showlegend=False, height=420)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(d.groupby(col).agg(records=("G3", "size"), mean_G3=("G3", "mean"),
                                    pass_rate=("passed", "mean")).round(3), width="stretch")
with t2:
    col = st.selectbox("Attribute", groupable, index=1, key="g2")
    mix = (d.groupby(col)["risk_level"].value_counts(normalize=True).rename("share").reset_index())
    fig = px.bar(mix, x=col, y="share", color="risk_level", color_discrete_map=C.RISK_COLORS,
                 category_orders={"risk_level": C.RISK_LABELS}, barmode="stack")
    fig.update_layout(yaxis_tickformat=".0%", height=420)
    st.plotly_chart(fig, width="stretch")
with t3:
    a, b = st.columns(2)
    x = a.selectbox("Rows", groupable, index=0, key="hx")
    y = b.selectbox("Columns", groupable, index=12, key="hy")
    pv = d.pivot_table(index=x, columns=y, values="passed", aggfunc="mean")
    fig = px.imshow(pv, text_auto=".0%", color_continuous_scale="RdYlGn", zmin=0, zmax=1, aspect="auto",
                    labels=dict(color="pass rate"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Cells with few records are noisy - hover to check, and compare with the counts table.")
    st.dataframe(d.pivot_table(index=x, columns=y, values="G3", aggfunc="size").fillna(0).astype(int))
with t4:
    num = C.NUMERIC_BASE + ["G1", "G2", "G3"]
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True)
    corr = d[num].corr(method=method)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=620)
    st.plotly_chart(fig, width="stretch")
    st.caption("Spearman is the default because most attributes are ordinal 1-5 scales.")
