import plotly.express as px
import streamlit as st

from app_pages.ui import FIELD_LABELS, card, field_name, page_header, service_or_stop, show_chart
from studentrisk import config as C

svc = service_or_stop()
df = svc.data.copy()

page_header("Explore the data", "Interactive views of the 1,044 records. Filter, group and compare.")

with st.sidebar:
    st.subheader("Filters", anchor=False)
    subj = st.multiselect("Subject", ["Math", "Portuguese"], default=["Math", "Portuguese"])
    school = st.multiselect("School", ["GP", "MS"], default=["GP", "MS"])
    sex = st.multiselect("Sex", ["F", "M"], default=["F", "M"])
d = df[df.subject.isin(subj) & df.school.isin(school) & df.sex.isin(sex)]
if d.empty:
    st.info("No records match the filters. Choose at least one value in each filter.")
    st.stop()

k = st.columns(4)
k[0].metric("Records selected", f"{len(d):,}")
k[1].metric("Mean final grade", f"{d.G3.mean():.2f}")
k[2].metric("Pass rate", f"{d.passed.mean():.1%}")
k[3].metric("High risk", f"{(d.risk_level == 'High').mean():.1%}")

groupable = ["studytime", "failures", "higher", "schoolsup", "famsup", "paid", "internet", "romantic", "goout",
             "Dalc", "Walc", "freetime", "health", "famrel", "Medu", "Fedu", "Mjob", "Fjob", "traveltime",
             "address", "famsize", "Pstatus", "guardian", "reason", "activities", "nursery", "age", "sex",
             "school", "subject", "cluster_name"]
names = {**FIELD_LABELS, "cluster_name": "Behaviour group"}
described = lambda c: f"{field_name(c)} - {C.SCHEMA[c]['desc']}" if c in C.SCHEMA else names.get(c, c)
axis = {**names, "G3": "Final grade (G3)", "share": "Share of records", "risk_level": "Risk level"}
table_columns = {"records": "Records", "mean_G3": st.column_config.NumberColumn("Mean final grade", format="%.2f"),
                 "pass_rate": st.column_config.ProgressColumn("Pass rate", format="percent", min_value=0, max_value=1)}

t1, t2, t3, t4 = st.tabs(["Grade by attribute", "Risk mix by attribute", "Two-attribute heatmap", "Correlations"])
with t1:
    with card("box", "Final grade by attribute"):
        col = st.selectbox("Attribute", groupable, index=1, key="g1", format_func=described)
        fig = px.box(d.sort_values(col), x=col, y="G3", color=col, points="outliers", labels=axis)
        fig.add_hline(y=9.5, line_dash="dash", annotation_text="pass mark", line_color=C.RISK_COLORS["High"])
        fig.update_layout(showlegend=False)
        show_chart(fig, height=420)
        st.caption("Each box spans the middle half of the grades; the line inside it is the median.")
    with card("boxtable", "The numbers behind the chart"):
        st.dataframe(d.groupby(col).agg(records=("G3", "size"), mean_G3=("G3", "mean"),
                                        pass_rate=("passed", "mean")).round(3), width="stretch",
                     column_config=table_columns)
with t2:
    with card("mix", "Risk mix by attribute"):
        col = st.selectbox("Attribute", groupable, index=1, key="g2", format_func=described)
        mix = (d.groupby(col)["risk_level"].value_counts(normalize=True).rename("share").reset_index())
        fig = px.bar(mix, x=col, y="share", color="risk_level", color_discrete_map=C.RISK_COLORS,
                     category_orders={"risk_level": C.RISK_LABELS}, barmode="stack", labels=axis)
        fig.update_layout(yaxis_tickformat=".0%")
        show_chart(fig, height=420)
        st.caption("Each bar adds up to 100% of the records with that value.")
with t3:
    with card("heat", "Pass rate for two attributes together"):
        a, b = st.columns(2)
        x = a.selectbox("Rows", groupable, index=0, key="hx", format_func=field_name)
        y = b.selectbox("Columns", groupable, index=12, key="hy", format_func=field_name)
        pv = d.pivot_table(index=x, columns=y, values="passed", aggfunc="mean")
        fig = px.imshow(pv, text_auto=".0%", color_continuous_scale="RdYlGn", zmin=0, zmax=1, aspect="auto",
                        labels=dict(color="pass rate", x=names.get(y, y), y=names.get(x, x)))
        show_chart(fig, height=420)
        st.caption("Cells with few records are noisy. Compare them with the record counts below.")
    with card("heatcounts", "Records in each cell"):
        st.dataframe(d.pivot_table(index=x, columns=y, values="G3", aggfunc="size").fillna(0).astype(int))
with t4:
    with card("corr", "Correlation between numeric attributes and grades"):
        num = C.NUMERIC_BASE + ["G1", "G2", "G3"]
        method = st.radio("Method", ["spearman", "pearson"], horizontal=True, format_func=str.capitalize)
        corr = d[num].corr(method=method)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        show_chart(fig, height=640)
        st.caption("Spearman is the default because most attributes are ordinal 1-5 scales. Correlation is not cause.")
