import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from plotly.subplots import make_subplots
import lib

st.set_page_config(page_title="Taxa heatmap", layout="wide")
st.title("Taxa × sample heatmap")
st.caption("Each column is a sample, each row a taxon. Samples are grouped by body site and then ordered by the "
           "variable you choose, with coloured strips on top showing which is which.")
lib.need_data(); meta = lib.load_meta(); cnt, tax = lib.need_taxa()
site_col = lib.site_selector(meta)
opts = lib.factor_options(meta)
fac = st.sidebar.selectbox("Order samples by", opts, index=lib.default_factor(opts))
if fac == site_col:
    st.info("Choose a variable other than the body-site column in the sidebar."); st.stop()
ranks = lib.taxa_ranks(tax)
rank = st.sidebar.selectbox("Taxonomic level", ranks, index=ranks.index("Genus") if "Genus" in ranks else 0)
topn = st.sidebar.slider("Number of taxa", 10, 60, 25)
transform = st.sidebar.radio("Colour scale", ["log10(% + 0.01)", "Percent", "z-score per taxon", "CLR"])
min_reads = st.sidebar.number_input("Drop samples with fewer reads than", 0, 50000, 1000, 500)
by = lib.taxa_by_rank(rank, min_reads)
by = by.drop(columns=[c for c in ["Unclassified"] if c in by.columns])
rel = by.div(by.sum(axis=1), axis=0) * 100
mt = meta.loc[rel.index, [site_col, fac]]
ok = mt.notna().all(axis=1); rel, mt = rel[ok], mt[ok]
sites = sorted(mt[site_col].unique()); forder = lib.natural_order(mt[fac]); frank = {v: i for i, v in enumerate(forder)}
sel_sites = st.sidebar.multiselect("Body sites", sites, default=sites)
mt = mt[mt[site_col].isin(sel_sites)]; rel = rel.loc[mt.index]
top = rel.mean().sort_values(ascending=False).head(topn).index
mt = mt.assign(_f=mt[fac].map(frank), _s=mt[site_col].map({s: i for i, s in enumerate(sites)})).sort_values(["_s", "_f"])
M = rel.loc[mt.index, top]
if transform.startswith("log10"): Z = np.log10(M + 0.01); cs, zmid = "Viridis", None
elif transform == "Percent": Z = M; cs, zmid = "Viridis", None
elif transform.startswith("z"): Z = (M - M.mean()) / M.std(ddof=0).replace(0, 1); cs, zmid = "RdBu_r", 0
else:
    L = np.log(M + 0.01); Z = L.sub(L.mean(axis=1), axis=0); cs, zmid = "RdBu_r", 0
Z = Z.T
site_colors = lib.color_map(sites)
sv = [sites.index(s) for s in mt[site_col]]
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.04, 0.04, 0.92], vertical_spacing=0.01)
sc = [[i / max(len(sites) - 1, 1), site_colors[s]] for i, s in enumerate(sites)]
if len(sites) == 1: sc = [[0, site_colors[sites[0]]], [1, site_colors[sites[0]]]]
fig.add_trace(go.Heatmap(z=[sv], x=list(mt.index), colorscale=sc, showscale=False, hovertext=[list(mt[site_col])],
                         hoverinfo="text"), row=1, col=1)
fig.add_trace(go.Heatmap(z=[list(mt["_f"])], x=list(mt.index), colorscale="Cividis", showscale=False,
                         hovertext=[[f"{fac}: {v}" for v in mt[fac]]], hoverinfo="text"), row=2, col=1)
fig.add_trace(go.Heatmap(z=Z.values, x=list(mt.index), y=list(Z.index), colorscale=cs, zmid=zmid,
                         colorbar=dict(title=transform, len=0.6, y=0.4)), row=3, col=1)
fig.update_xaxes(showticklabels=False); fig.update_yaxes(showticklabels=False, row=1, col=1)
fig.update_yaxes(showticklabels=False, row=2, col=1); fig.update_yaxes(autorange="reversed", row=3, col=1)
fig.update_layout(height=max(500, 22 * len(Z) + 120), margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, use_container_width=True)
st.caption("Top strip: body site (" + ", ".join(f"{s}" for s in sites) + "). Second strip: " + fac +
           " from low (dark) to high (light) in the order " + "  →  ".join(map(str, forder)) + ". "
           "Taxa shown are the most abundant overall at this level.")
