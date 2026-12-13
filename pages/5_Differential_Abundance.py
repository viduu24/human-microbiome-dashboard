import numpy as np, pandas as pd, plotly.express as px, streamlit as st
import lib
from ancom import ancom

st.set_page_config(page_title="Differential abundance (ANCOM)", layout="wide")
st.title("Differential abundance: ANCOM")
st.caption("Analysis of Composition of Microbiomes (Mandal et al. 2015): tests log-ratios between every pair of taxa "
           "across the groups you choose. This is the compositionally correct way to find taxa that differ, because a "
           "plain test on percentages is not valid when each sample's values sum to 100%.")
lib.need_data(); meta = lib.load_meta(); cnt, tax = lib.need_taxa()
site_col = lib.site_selector(meta)
sites = sorted(meta[site_col].dropna().unique())
opts = [c for c in lib.factor_options(meta, 12)]
fac_default = opts.index(site_col) if site_col in opts else 0
fac = st.sidebar.selectbox("Group by", opts, index=fac_default,
                           help="Only variables with 12 or fewer levels (ANCOM is slow with many groups).")
ranks = [r for r in lib.taxa_ranks(tax) if r != "Species"]
rank = st.sidebar.selectbox("Taxonomic level", ranks, index=ranks.index("Family") if "Family" in ranks else 0)
min_reads = st.sidebar.number_input("Drop samples with fewer reads than", 0, 50000, 1000, 500)
SCOPE_ALL, SCOPE_EACH = "All sites pooled", "Every body site separately"
scope = st.sidebar.selectbox("Samples", [SCOPE_ALL] + ([SCOPE_EACH] if fac != site_col else []) +
                             ([s for s in sites] if fac != site_col else []))
prev = st.sidebar.slider("Only taxa present in at least (% of samples)", 1, 80, 20)
max_taxa = st.sidebar.slider("Max taxa (most prevalent kept)", 20, 200, 80, 10,
                             help="ANCOM compares every pair of taxa, so runtime grows with the square of this.")
alpha = st.sidebar.slider("Significance level (alpha)", 0.01, 0.20, 0.05, 0.01)
w_thr = st.sidebar.slider("W ratio threshold for 'detected'", 0.5, 0.95, 0.7, 0.05)

by = lib.taxa_by_rank(rank, min_reads)
by = by.drop(columns=[c for c in ["Unclassified"] if c in by.columns])
mt = meta.loc[by.index]

def run_one(mask):
    c = by.loc[mask]; g = mt.loc[mask, fac]; ok = g.notna(); c, g = c[ok], g[ok]
    keep = c.columns[(c > 0).mean() * 100 >= prev]
    keep = (c[keep] > 0).mean().sort_values(ascending=False).head(max_taxa).index
    c = c[keep]; c = c.loc[:, c.sum() > 0]
    if g.nunique() < 2 or c.shape[1] < 3: return None
    return ancom(c, g.astype(str), alpha=alpha, w_threshold=w_thr)

if st.button("Run ANCOM", type="primary"):
    parts = []
    with st.spinner("Running ANCOM (can take a minute)..."):
        if scope == SCOPE_EACH:
            for s_ in sites:
                r = run_one((mt[site_col] == s_).to_numpy())
                if r is not None: parts.append(r.assign(**{"Body site": s_}))
        else:
            mask = (mt[site_col] == scope).to_numpy() if scope in sites else np.ones(len(mt), bool)
            r = run_one(mask)
            if r is not None: parts.append(r)
    st.session_state["h_ancom"] = (pd.concat(parts) if parts else None, f"{rank} level, grouped by {fac}, {scope}")
if st.session_state.get("h_ancom") is None:
    st.info("Choose settings in the sidebar, then click **Run ANCOM**.")
else:
    result, desc = st.session_state["h_ancom"]
    if result is None or result.empty:
        st.warning("Nothing could be tested with these settings (too few taxa or groups)."); st.stop()
    per = "Body site" in result.columns
    st.subheader(f"{int(result['detected'].sum())} differentially abundant {'taxon-site results' if per else 'taxa'} ({desc})")
    res = result.reset_index()
    if "taxon" not in res.columns:
        res = res.rename(columns={res.columns[0]: "taxon"})
    plot_df = (res.sort_values("W_ratio", ascending=False).groupby("Body site").head(15) if per
               else res.sort_values("W_ratio", ascending=False).head(30)).sort_values("W_ratio")
    fig = px.bar(plot_df, x="W_ratio", y="taxon", color="detected", orientation="h",
                 facet_col="Body site" if per else None,
                 color_discrete_map={True: "#2E86AB", False: "#B8C6D1"},
                 labels={"W_ratio": "W: fraction of significant pairwise tests", "taxon": ""},
                 height=max(500, 24 * (15 if per else 30)))
    if per:
        fig.update_yaxes(matches=None, showticklabels=True); fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(res, hide_index=True, use_container_width=True)
    st.download_button("Download ANCOM results (CSV)", res.to_csv(index=False).encode(), f"ancom_{rank}_{fac}.csv")
    st.caption("W is the share of the other taxa against which this taxon's log-ratio differs between groups. "
               "'Detected' means W ratio ≥ the threshold. ANCOM is conservative: expect few detections.")
