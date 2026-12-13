import numpy as np, pandas as pd, plotly.express as px, streamlit as st
import lib

st.set_page_config(page_title="Human decomposition microbiome", layout="wide")
st.title("Human decomposition microbiome: body sites")
lib.need_data()
asv, meta = lib.load_asv(), lib.load_meta()

st.markdown("Mouth, nose and rectum samples from decomposing human donors. "
            "Use **Body site comparison** (left) for alpha and beta diversity.")

depth = (asv.sum(axis=1)).rename("reads").to_frame().join(meta, how="left")
site_cols = [c for c in meta.columns if meta[c].nunique() <= 12]
site_col = st.sidebar.selectbox("Body-site column", site_cols,
                                index=lib.default_site_index(site_cols), key="site_col")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Samples", f"{len(asv):,}")
c2.metric("ASVs", f"{asv.shape[1]:,}")
c3.metric("Median reads", f"{int(depth['reads'].median()):,}")
c4.metric("Individuals", f"{meta['Pack_ID'].nunique()}" if "Pack_ID" in meta else "n/a")

st.subheader("Sequencing depth (QC)")
depth["log10 reads"] = np.log10(depth["reads"].clip(lower=1))
fig = px.histogram(depth.dropna(subset=[site_col]), x="log10 reads", color=site_col, nbins=50, barmode="overlay",
                   opacity=.65, color_discrete_map=lib.color_map(depth[site_col].dropna().unique()))
ticks = [2, 3, 4, 5]
fig.update_xaxes(tickvals=ticks, ticktext=[f"{10**t:,}" for t in ticks], title="reads per sample (log scale)")
fig.update_yaxes(title="samples")
st.plotly_chart(fig, use_container_width=True)

st.markdown("**Samples lost at each rarefaction depth, by body site**")
rows = []
for d in [1000, 2000, 5000, 7500, 10000, 15000, 20000]:
    lost = depth[depth["reads"] < d].groupby(site_col).size()
    tot = depth.groupby(site_col).size()
    r = {"depth": d}
    for s in tot.index:
        r[s] = f"{int(lost.get(s, 0))} / {int(tot[s])} ({100*lost.get(s,0)/tot[s]:.0f}%)"
    rows.append(r)
st.dataframe(pd.DataFrame(rows).set_index("depth"), use_container_width=True)
st.caption("If one body site loses many more samples than the others, a high rarefaction depth "
           "biases the site comparison. Choose the depth in the sidebar of the other pages.")
