import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from scipy import stats
import lib

st.set_page_config(page_title="Taxa over PMI", layout="wide")
st.title("How do taxa change with PMI (or another ordered variable)?")
lib.need_data(); meta = lib.load_meta(); cnt, tax = lib.need_taxa()
site_col = lib.site_selector(meta)
opts = lib.factor_options(meta)
fac = st.sidebar.selectbox("X-axis variable", opts, index=lib.default_factor(opts))
if fac == site_col:
    st.info("Choose a variable other than the body-site column in the sidebar."); st.stop()
opts2 = ["(none)"] + [o for o in opts if o not in (fac, site_col)]
fac2 = st.sidebar.selectbox("Second variable (optional)", opts2,
                            help="Draws one line per level of this variable, with a row of panels for each body site.")
fac2 = None if fac2 == "(none)" else fac2
ranks = lib.taxa_ranks(tax)
rank = st.sidebar.selectbox("Taxonomic level", ranks, index=ranks.index("Genus") if "Genus" in ranks else 0)
min_reads = st.sidebar.number_input("Drop samples with fewer reads than", 0, 50000, 1000, 500)
by = lib.taxa_by_rank(rank, min_reads)
rel = by.div(by.sum(axis=1), axis=0) * 100
d_meta = meta.loc[rel.index, [site_col, fac] + ([fac2] if fac2 else [])].dropna()
rel = rel.loc[d_meta.index]
order = lib.natural_order(d_meta[fac]); rank_of = {v: i for i, v in enumerate(order)}
st.caption("Order used: " + "  →  ".join(map(str, order)) + ". Percentages are of each sample's reads.")
sites = sorted(d_meta[site_col].unique()); cmap = lib.color_map(sites)
named = [t for t in rel.mean().sort_values(ascending=False).index if t != "Unclassified"]
pick = st.multiselect("Taxa to plot", named, default=named[:6])
sel_sites = st.multiselect("Body sites", sites, default=sites)
err = st.checkbox("Show error bars (standard error)", True)
if not pick or not sel_sites:
    st.info("Choose at least one taxon and one body site."); st.stop()
long = rel[pick].join(d_meta).melt(id_vars=[site_col, fac] + ([fac2] if fac2 else []), var_name="taxon", value_name="pct")
long = long[long[site_col].isin(sel_sites)]
g = long.groupby(["taxon", site_col, fac] + ([fac2] if fac2 else []))["pct"].agg(["mean", "sem", "count"]).reset_index()
if fac2:
    order2 = lib.natural_order(d_meta[fac2])
    fig = px.line(g, x=fac, y="mean", error_y="sem" if err else None, color=fac2, facet_col="taxon", facet_row=site_col,
                  markers=True, category_orders={fac: order, site_col: sites, "taxon": pick, fac2: order2},
                  labels={"mean": "mean % of reads"}, height=max(380, 280 * len(sel_sites)),
                  color_discrete_sequence=px.colors.qualitative.Safe)
    st.caption("Panels: one column per taxon, one row per body site; one line per level of " + fac2 + ". "
               "Splitting further leaves fewer samples per point, so keep the number of taxa small.")
else:
    fig = px.line(g, x=fac, y="mean", error_y="sem" if err else None, color=site_col, facet_col="taxon", facet_col_wrap=2,
                  markers=True, color_discrete_map=cmap, category_orders={fac: order, site_col: sites, "taxon": pick},
                  labels={"mean": "mean % of reads"}, height=max(380, 300 * ((len(pick) + 1) // 2)))
fig.update_yaxes(matches=None, showticklabels=True); fig.update_xaxes(matches=None, showticklabels=True)
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
st.plotly_chart(fig, use_container_width=True)
st.caption("Each point is the average over the samples at that level. Levels with few samples are noisy: check the counts below.")

st.subheader("Steady trend with the ordered variable (Spearman), per body site")
rows = []
levels2 = sorted(long[fac2].unique(), key=lambda v: order2.index(v)) if fac2 else [None]
for t in pick:
    for s_ in sel_sites:
        for l2 in levels2:
            d = long[(long.taxon == t) & (long[site_col] == s_)]
            if fac2: d = d[d[fac2] == l2]
            if d[fac].nunique() < 3 or d.pct.nunique() < 2: continue
            rho, p = stats.spearmanr(d[fac].map(rank_of), d.pct)
            row = {"Taxon": t, "Body site": s_}
            if fac2: row[fac2] = l2
            rows.append({**row, "Samples": len(d), "rho": rho, "p": p})
res = pd.DataFrame(rows)
if len(res):
    res["q (BH)"] = lib.bh(res["p"]); res = res.sort_values("q (BH)")
    st.dataframe(res.round(4), hide_index=True, use_container_width=True)
    st.download_button("Download trends (CSV)", res.to_csv(index=False).encode(), "taxa_trends.csv")
    st.caption("rho > 0: the taxon rises along the order; rho < 0: it falls. q is corrected for the number of "
               "taxon-by-site tests shown. Compositional caution: percentages sum to 100, so rises and falls are linked.")
with st.expander("Samples per level and body site"):
    st.dataframe(d_meta.groupby([fac, site_col]).size().unstack(fill_value=0).reindex(order), use_container_width=True)
