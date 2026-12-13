from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui import card, page_header, service_or_stop, show_chart
from studentrisk import config as C
from studentrisk.clustering import READABLE

svc = service_or_stop()
df = svc.data
prof = svc.cluster_profiles
cm = svc.metrics["clustering"]

page_header("Student behaviour groups",
            "K-Means clustering on 17 behaviour features (study, attendance, social life, alcohol, support). Grades were "
            "not used.")

for col, (i, g) in zip(st.columns(len(prof)), prof.iterrows()):
    with col, card(f"group{i}", height="stretch"):
        st.html(f"""<div class="group"><h4>{escape(g['name'])}</h4>
          <div class="size">{int(g['size'])} records, {g['share']:.0%} of all</div>
          <dl><dt>Mean final grade</dt><dd>{g['mean_G3']:.2f}</dd><dt>Pass rate</dt><dd>{g['pass_rate']:.1%}</dd>
          <dt>High-risk rate</dt><dd>{g['high_risk_rate']:.1%}</dd></dl>
          <div class="bar"><span style="width:{g['high_risk_rate']:.1%}"></span></div>
          <p>{escape(g['description'].capitalize())}.</p></div>""")
st.caption("A group summarises what a set of records reported at one time. It is not a fixed trait of a student and it "
           "does not explain why grades differ.")

c = st.columns(4)
c[0].metric("Clusters (k)", cm["k"])
c[1].metric("Silhouette (K-Means)", f"{cm['silhouette_kmeans']:.3f}")
c[2].metric("Silhouette (Ward hierarchical)", f"{cm['silhouette_agglomerative']:.3f}")
c[3].metric("Agreement K-Means vs Ward (ARI)", f"{cm['ari_kmeans_vs_agglomerative']:.2f}")
st.info("A silhouette of about 0.12 means the groups overlap: behaviour varies on a continuum, so the groups are useful "
        "summaries, not sharply separated types. Ward gives a related grouping, but agreement alone does not establish "
        "stability.", icon=":material/info:")

with card("outcomes", "Group outcomes"):
    show = prof[["name", "description", "size", "share", "mean_G3", "pass_rate", "high_risk_rate"]].copy()
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "name": "Group", "description": "Most distinctive behaviour", "size": "Records",
        "share": st.column_config.NumberColumn("Share", format="percent"),
        "pass_rate": st.column_config.ProgressColumn("Pass rate", format="percent", min_value=0, max_value=1),
        "high_risk_rate": st.column_config.ProgressColumn("High-risk rate", format="percent", min_value=0, max_value=1),
        "mean_G3": st.column_config.NumberColumn("Mean G3", format="%.2f")})

names = {"cluster_name": "Behaviour group", "risk_level": "Risk level", "share": "Share of records",
         "G3": "Final grade (G3)", "studytime": "Study time", "failures": "Past failures", "Walc": "Weekend alcohol",
         "absences": "Absences", "subject": "Subject"}
t1, t2, t3, t4 = st.tabs(["Map (PCA)", "Behaviour profiles", "Risk mix", "Grade distribution"])
with t1, card("map", "Records on two principal components"):
    d = df.sample(len(df), random_state=0)
    color_by = st.radio("Colour points by", ["cluster_name", "risk_level"], horizontal=True,
                        format_func=lambda v: names[v])
    fig = px.scatter(d, x="pc1", y="pc2", color=color_by, opacity=0.7,
                     color_discrete_map=C.RISK_COLORS if color_by == "risk_level" else None,
                     hover_data=["subject", "G3", "studytime", "failures", "Walc", "absences"], labels=names)
    ev = cm["pca_explained_variance"]
    fig.update_layout(xaxis_title=f"PC1 ({ev[0]:.0%} of variance)", yaxis_title=f"PC2 ({ev[1]:.0%})")
    show_chart(fig, height=540)
    st.caption("Two principal components of the standardised behaviour features. Only "
               f"{sum(ev):.0%} of the variance is visible here, so some overlap is a projection artefact.")
with t2:
    feats = C.CLUSTER_FEATURES
    # z-score of each cluster mean vs the whole population
    base = df[feats].copy()
    for f in feats:
        if f in C.BINARY_YESNO:
            base[f] = (base[f] == "yes").astype(int)
    z = (prof[feats] - base.mean()) / base.std()
    z.index = prof["name"]
    with card("profiles", "How each group differs from the average"):
        fig = px.imshow(z.rename(columns=READABLE), color_continuous_scale="RdBu_r", zmin=-2, zmax=2, text_auto=".1f",
                        aspect="auto", labels=dict(color="std. dev. from average", x="", y=""))
        show_chart(fig, height=420)
        st.caption("Each cell shows how far the group's average is from the overall average, in standard deviations.")
    with card("radar", "One group in detail"):
        pick = st.selectbox("Radar for a group", prof["name"])
        row = z.loc[pick]
        fig = go.Figure(go.Scatterpolar(r=row.clip(-2, 2).values, theta=[READABLE[f] for f in feats], fill="toself",
                                        line_color="#0B8F84", name=pick,
                                        hovertemplate="%{theta}: %{r:.2f} standard deviations<extra></extra>"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[-2, 2])))
        show_chart(fig, height=470)
with t3, card("riskmix", "Risk levels inside each group"):
    mix = df.groupby("cluster_name")["risk_level"].value_counts(normalize=True).rename("share").reset_index()
    fig = px.bar(mix, x="share", y="cluster_name", color="risk_level", orientation="h", color_discrete_map=C.RISK_COLORS,
                 category_orders={"risk_level": C.RISK_LABELS}, labels={**names, "cluster_name": ""})
    fig.update_layout(xaxis_tickformat=".0%")
    show_chart(fig, height=360)
with t4, card("grades", "Final grades inside each group"):
    fig = px.violin(df, x="cluster_name", y="G3", color="cluster_name", box=True,
                    labels={**names, "cluster_name": ""})
    fig.add_hline(y=9.5, line_dash="dash", line_color=C.RISK_COLORS["High"], annotation_text="pass mark")
    fig.update_layout(showlegend=False)
    show_chart(fig, height=450)

with st.expander("How k was chosen"):
    ks_path = C.ARTIFACTS_DIR / "k_selection.csv"
    ks = pd.read_csv(ks_path) if ks_path.exists() else None
    if ks is not None:
        a, b = st.columns(2)
        with a:
            show_chart(px.line(ks, x="k", y="inertia", markers=True, title="Elbow (inertia)"), height=320)
        with b:
            fig = px.line(ks, x="k", y=["kmeans_silhouette", "agglo_silhouette"], markers=True, title="Silhouette",
                          labels={"value": "Silhouette", "variable": ""})
            show_chart(fig, height=320)
        st.dataframe(ks.round(3), hide_index=True)
    st.markdown(f"Rule: {cm['selection_rule']}. k = 4 has the highest K-Means silhouette of all k tested (0.124; k = 2 "
                "is 0.123 but only gives one broad split), its Ward silhouette ties the best, and its "
                "partition agrees with Ward clustering (ARI 0.68), so the groups are not an artefact of one algorithm.")
