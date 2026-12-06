import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui import page_header, service_or_stop
from studentrisk import config as C
from studentrisk.clustering import READABLE

svc = service_or_stop()
df = svc.data
prof = svc.cluster_profiles
cm = svc.metrics["clustering"]

page_header("👥 Student behaviour groups",
            "K-Means clustering on 17 behaviour features (study, attendance, social life, alcohol, support) - grades were NOT used.")

c = st.columns(4)
c[0].metric("Clusters (k)", cm["k"])
c[1].metric("Silhouette (K-Means)", f"{cm['silhouette_kmeans']:.3f}")
c[2].metric("Silhouette (Ward hierarchical)", f"{cm['silhouette_agglomerative']:.3f}")
c[3].metric("Agreement K-Means vs Ward (ARI)", f"{cm['ari_kmeans_vs_agglomerative']:.2f}")
st.caption("Silhouette ≈ 0.12 means the groups overlap: behaviour varies on a continuum, so groups are useful summaries, "
           "not sharply separated types. Agreement with an independent hierarchical method (ARI 0.68) shows they are stable.")

st.subheader("Group outcomes")
show = prof[["name", "description", "size", "share", "mean_G3", "pass_rate", "high_risk_rate"]].copy()
st.dataframe(show, hide_index=True, width="stretch", column_config={
    "share": st.column_config.NumberColumn(format="percent"),
    "pass_rate": st.column_config.ProgressColumn("pass rate", format="percent", min_value=0, max_value=1),
    "high_risk_rate": st.column_config.ProgressColumn("High-risk rate", format="percent", min_value=0, max_value=1),
    "mean_G3": st.column_config.NumberColumn(format="%.2f")})

t1, t2, t3, t4 = st.tabs(["Map (PCA)", "Behaviour profiles", "Risk mix", "Grade distribution"])
with t1:
    d = df.sample(len(df), random_state=0)
    color_by = st.radio("Colour points by", ["cluster_name", "risk_level"], horizontal=True)
    fig = px.scatter(d, x="pc1", y="pc2", color=color_by, opacity=0.7,
                     color_discrete_map=C.RISK_COLORS if color_by == "risk_level" else None,
                     hover_data=["subject", "G3", "studytime", "failures", "Walc", "absences"])
    ev = cm["pca_explained_variance"]
    fig.update_layout(height=520, xaxis_title=f"PC1 ({ev[0]:.0%} of variance)", yaxis_title=f"PC2 ({ev[1]:.0%})")
    st.plotly_chart(fig, width="stretch")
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
    fig = px.imshow(z.rename(columns=READABLE), color_continuous_scale="RdBu_r", zmin=-2, zmax=2, text_auto=".1f",
                    aspect="auto", labels=dict(color="std. dev. from average"))
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")
    st.caption("Each cell: how far the group's average is from the overall average, in standard deviations.")
    pick = st.selectbox("Radar for a group", prof["name"])
    row = z.loc[pick]
    fig = go.Figure(go.Scatterpolar(r=row.clip(-2, 2).values, theta=[READABLE[f] for f in feats], fill="toself"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[-2, 2])), height=450)
    st.plotly_chart(fig, width="stretch")
with t3:
    mix = df.groupby("cluster_name")["risk_level"].value_counts(normalize=True).rename("share").reset_index()
    fig = px.bar(mix, x="share", y="cluster_name", color="risk_level", orientation="h", color_discrete_map=C.RISK_COLORS,
                 category_orders={"risk_level": C.RISK_LABELS})
    fig.update_layout(xaxis_tickformat=".0%", height=360)
    st.plotly_chart(fig, width="stretch")
with t4:
    fig = px.violin(df, x="cluster_name", y="G3", color="cluster_name", box=True)
    fig.add_hline(y=9.5, line_dash="dash")
    fig.update_layout(showlegend=False, height=450)
    st.plotly_chart(fig, width="stretch")

with st.expander("How k was chosen"):
    ks_path = C.ARTIFACTS_DIR / "k_selection.csv"
    ks = pd.read_csv(ks_path) if ks_path.exists() else None
    if ks is not None:
        a, b = st.columns(2)
        fig = px.line(ks, x="k", y="inertia", markers=True, title="Elbow (inertia)")
        a.plotly_chart(fig, width="stretch")
        fig = px.line(ks, x="k", y=["kmeans_silhouette", "agglo_silhouette"], markers=True, title="Silhouette")
        b.plotly_chart(fig, width="stretch")
        st.dataframe(ks.round(3), hide_index=True)
    st.markdown(f"Rule: {cm['selection_rule']}. k = 4 has the highest K-Means silhouette of all k tested (0.124; k = 2 "
                "is 0.123 but only separates 'engaged' from 'not engaged'), its Ward silhouette ties the best, and its "
                "partition agrees strongly with Ward clustering (ARI 0.68), so the groups are not an artefact of one algorithm.")
