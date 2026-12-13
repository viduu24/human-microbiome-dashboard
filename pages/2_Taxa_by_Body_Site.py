import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from scipy import stats
import lib

st.set_page_config(page_title="Taxa by body site", layout="wide")
st.title("How do the bacteria change with body site?")
lib.need_data()
meta = lib.load_meta()
cnt, tax = lib.need_taxa()

st.caption("Each sample's reads are turned into percentages (relative abundance) of named bacterial groups. "
           "A taxon is a named group of bacteria at a chosen level: phylum is a broad group, genus is much more specific.")

# ------------------------------------------------------------------ settings
cols = [c for c in meta.columns if meta[c].nunique() <= 12]
site_col = st.sidebar.selectbox("Body-site column", cols, index=lib.default_site_index(cols), key="site_col")
ranks = [r for r in ["Phylum", "Class", "Order", "Family", "Genus", "Species"] if r in tax.columns]
rank = st.sidebar.selectbox("Taxonomic level", ranks, index=ranks.index("Genus") if "Genus" in ranks else 0,
                            help="Phylum is the broadest. Genus is usually the most detailed level you can trust "
                                 "(most reads cannot be named down to species).")
split_opts = ["(none)"] + [c for c in lib.factor_options(meta, 20) if c != site_col]
split_col = st.sidebar.selectbox("Also split by (optional)", split_opts,
                                 help="Adds another variable such as Sex or Country. Section 1 then shows each body site "
                                      "split by that variable, section 3 colours the one-taxon plot by it, and a new "
                                      "section tests that variable within each body site.")
split_col = None if split_col == "(none)" else split_col
topn = st.sidebar.slider("Taxa to show", 5, 30, 12)
min_reads = st.sidebar.number_input("Drop samples with fewer reads than", 0, 50000, 1000, 500,
                                    help="Samples with very few reads give unreliable percentages.")
prev = st.sidebar.slider("Only test taxa present in at least (% of samples)", 1, 50, 10)

common = cnt.index.intersection(meta.index)
cnt = cnt.loc[common]
tot = cnt.sum(axis=1)
dropped = int((tot < min_reads).sum())
cnt = cnt[tot >= min_reads]
st.sidebar.caption(f"{len(cnt)} samples used, {dropped} dropped (< {min_reads:,} reads)")

lab = tax[rank].fillna("Unclassified").astype(str).replace({"": "Unclassified", "nan": "Unclassified"})
by_rank = cnt.T.groupby(lab.reindex(cnt.columns).values).sum().T
rel = by_rank.div(by_rank.sum(axis=1), axis=0) * 100          # percent
site = meta.loc[rel.index, site_col]
rel = rel[site.notna()]; site = site[site.notna()]
levels = sorted(site.unique()); cmap = lib.color_map(levels)
if split_col:
    split = meta.loc[rel.index, split_col]
    split_levels = lib.natural_order(split.dropna())
    n_nosplit = int(split.isna().sum())
    if n_nosplit:
        st.caption(f"{n_nosplit} samples have no value for {split_col}; they are left out of the split views "
                   f"(sections 1, 3 and 4) but still count in the body-site tests.")

mean_site = rel.groupby(site).mean().T                          # taxa x site
order = mean_site.mean(axis=1).sort_values(ascending=False)
named = [t for t in order.index if t != "Unclassified"]
top = named[:topn]
classified = 100 - mean_site.loc["Unclassified"] if "Unclassified" in mean_site.index else None
if classified is not None:
    st.caption(f"Share of reads that could be named at {rank} level: "
               + ", ".join(f"{k} {v:.0f}%" for k, v in classified.items()) + ". The rest is 'Unclassified'.")

# ------------------------------------------------------------------ 1. composition
st.subheader(f"1. Average composition of each body site ({rank} level)")
view = st.radio("View", ["Stacked bars", "Heatmap"], horizontal=True)
if split_col:
    ok = split.notna()
    grp = pd.Series(list(zip(site[ok], split[ok])), index=rel.index[ok])
    ms = rel[ok].groupby([site[ok].values, split[ok].values]).mean().T        # taxa x (site, split)
    ns = rel[ok].groupby([site[ok].values, split[ok].values]).size()
    plot = ms.loc[top].copy(); plot.loc["Other / unclassified"] = 100 - plot.sum()
    long = plot.T.reset_index(); long.columns = [site_col, split_col] + list(plot.index)
    long = long.melt(id_vars=[site_col, split_col], var_name=rank, value_name="Mean %")
    long["n"] = [ns[(a, b)] for a, b in zip(long[site_col], long[split_col])]
    if view == "Stacked bars":
        fig = px.bar(long, x=split_col, y="Mean %", color=rank, facet_col=site_col, hover_data=["n"],
                     category_orders={site_col: levels, split_col: split_levels},
                     color_discrete_sequence=px.colors.qualitative.Safe + px.colors.qualitative.Pastel)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_xaxes(matches=None)
        fig.update_layout(yaxis_title="average % of reads")
    else:
        hm = plot.drop(index="Other / unclassified"); hm.columns = [f"{a} · {b}" for a, b in hm.columns]
        fig = px.imshow(hm, text_auto=".1f", aspect="auto", color_continuous_scale="Viridis", labels=dict(color="Mean %"))
        fig.update_xaxes(side="top"); fig.update_layout(height=max(350, 28 * len(hm)))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Each bar averages the samples in that body site and {split_col} group (hover to see how many). "
               "Groups with only a few samples are noisy.")
    with st.expander("Samples per group"):
        st.dataframe(ns.unstack(fill_value=0), use_container_width=True)
    st.markdown("**Body sites combined (no split):**")
plot = mean_site.loc[top].copy()
plot.loc["Other / unclassified"] = 100 - plot.sum()
long = plot.reset_index().melt(id_vars="index", var_name=site_col, value_name="Mean %").rename(columns={"index": rank})
if view == "Stacked bars":
    fig = px.bar(long, x=site_col, y="Mean %", color=rank, category_orders={site_col: levels},
                 color_discrete_sequence=px.colors.qualitative.Safe + px.colors.qualitative.Pastel)
    fig.update_layout(yaxis_title="average % of reads in the site")
else:
    hm = plot.drop(index="Other / unclassified")[levels]
    fig = px.imshow(hm, text_auto=".1f", aspect="auto", color_continuous_scale="Viridis",
                    labels=dict(color="Mean %"))
    fig.update_xaxes(side="top")
    fig.update_layout(height=max(350, 28 * len(hm)))
st.plotly_chart(fig, use_container_width=True)
st.caption("Each bar is the average over all samples from that body site. Averages hide how much samples vary, "
           "so check the individual-sample view and the tests below before drawing conclusions.")

with st.expander("Show every sample (stacked bars, sorted by body site)"):
    s_order = site.sort_values(kind="stable").index
    sp = rel.loc[s_order, top].copy(); sp["Other / unclassified"] = 100 - sp.sum(axis=1)
    sl = sp.reset_index().rename(columns={"index": "sample"}); sl = sl.rename(columns={sl.columns[0]: "sample"})
    sl[site_col] = site.loc[s_order].values
    sl = sl.melt(id_vars=["sample", site_col], var_name=rank, value_name="%")
    f2 = px.bar(sl, x="sample", y="%", color=rank, facet_col=site_col, facet_col_spacing=0.01,
                category_orders={site_col: levels},
                color_discrete_sequence=px.colors.qualitative.Safe + px.colors.qualitative.Pastel)
    f2.update_xaxes(showticklabels=False, matches=None); f2.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    st.plotly_chart(f2, use_container_width=True)

# ------------------------------------------------------------------ 2. which taxa differ
st.subheader("2. Which taxa differ between body sites?")
present = (rel > 0).mean() * 100
cand = [t for t in rel.columns if t != "Unclassified" and present[t] >= prev]
rows = []
for t in cand:
    groups = [rel.loc[site == lv, t].to_numpy() for lv in levels if (site == lv).sum() > 2]
    if len(groups) < 2 or all(np.ptp(g) == 0 for g in groups):
        continue
    p = stats.kruskal(*groups).pvalue
    means = {lv: rel.loc[site == lv, t].mean() for lv in levels}
    hi, lo = max(means, key=means.get), min(means, key=means.get)
    rows.append({rank: t, **{f"mean % {lv}": means[lv] for lv in levels}, "Highest in": hi,
                 "Highest / lowest": means[hi] / means[lo] if means[lo] > 0 else np.inf, "p": p})
res = pd.DataFrame(rows)
if len(res):
    res["q (BH)"] = lib.bh(res["p"]); res = res.sort_values("q (BH)").reset_index(drop=True)
    n_sig = int((res["q (BH)"] < 0.05).sum())
    st.write(f"**{n_sig} of {len(res)} tested {rank.lower()} groups differ between sites (q < 0.05).**")
    show = res.copy()
    show["Highest / lowest"] = show["Highest / lowest"].replace(np.inf, np.nan)
    st.dataframe(show.head(50).round(4), hide_index=True, use_container_width=True)
    st.download_button("Download full table (CSV)", res.to_csv(index=False).encode(), f"taxa_by_site_{rank}.csv")
    st.caption("Kruskal-Wallis test per taxon on percentages; q is p adjusted for testing many taxa at once. "
               "Percentages add to 100 within a sample, so when one taxon goes up others must go down. "
               "Treat this as a screen for interesting taxa, not proof of a real change in absolute numbers.")
else:
    st.info("No taxa passed the prevalence filter. Lower it in the sidebar.")

# ------------------------------------------------------------------ 3. one taxon
st.subheader("3. Look at one taxon")
pick_list = list(res[rank]) if len(res) else named
pick = st.selectbox("Taxon", pick_list, help="Sorted with the most significant first.")
d = pd.DataFrame({"value": rel[pick], site_col: site})
if "Pack_ID" in meta:
    d["Pack_ID"] = meta.loc[d.index, "Pack_ID"]
if split_col:
    d[split_col] = split.reindex(d.index)
    f3 = px.box(d.dropna(subset=[split_col]), x=site_col, y="value", color=split_col, points="all",
                category_orders={site_col: levels, split_col: split_levels},
                color_discrete_sequence=px.colors.qualitative.Safe, labels={"value": f"{pick} (% of reads)"})
else:
    f3 = px.box(d, x=site_col, y="value", color=site_col, points="all", color_discrete_map=cmap,
                category_orders={site_col: levels}, labels={"value": f"{pick} (% of reads)"})
    f3.update_layout(showlegend=False)
st.plotly_chart(f3, use_container_width=True)
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Pairs of sites (Mann-Whitney, BH-adjusted)**")
    st.dataframe(lib.pairwise_mwu(d, "value", site_col).round(4), hide_index=True, use_container_width=True)
with c2:
    if "Pack_ID" in d:
        st.markdown("**Same individual at both sites (Wilcoxon, BH-adjusted)**")
        st.dataframe(lib.paired_wilcoxon(d, "value", site_col, "Pack_ID").round(4), hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ 4. split variable within each site
if split_col:
    st.subheader(f"4. Which taxa differ by {split_col} within each body site?")
    ok = split.notna()
    rows = []
    for lv in levels:
        in_site = (site == lv) & ok
        grp_levels = [g for g in split_levels if (in_site & (split == g)).sum() > 2]
        if len(grp_levels) < 2:
            continue
        for t in cand:
            groups = [rel.loc[in_site & (split == g), t].to_numpy() for g in grp_levels]
            if all(np.ptp(g) == 0 for g in groups):
                continue
            means = {g: rel.loc[in_site & (split == g), t].mean() for g in grp_levels}
            hi = max(means, key=means.get)
            rows.append({"Body site": lv, rank: t, **{f"mean % {g}": means[g] for g in grp_levels},
                         "Highest in": hi, "p": stats.kruskal(*groups).pvalue})
    r4 = pd.DataFrame(rows)
    if len(r4):
        r4["q (BH)"] = lib.bh(r4["p"]); r4 = r4.sort_values("q (BH)").reset_index(drop=True)
        st.write(f"**{int((r4['q (BH)'] < 0.05).sum())} of {len(r4)} body-site by taxon tests differ by "
                 f"{split_col} (q < 0.05).**")
        st.dataframe(r4.head(50).round(4), hide_index=True, use_container_width=True)
        st.download_button("Download table (CSV)", r4.to_csv(index=False).encode(), f"taxa_by_{split_col}.csv")
        st.caption("Kruskal-Wallis per taxon, run separately inside each body site so site differences cannot masquerade "
                   f"as {split_col} differences; q corrects for all tests shown. Groups with 3 or fewer samples are skipped. "
                   "If one person contributes several samples this is not a repeated-measures test.")
    else:
        st.info(f"Not enough samples per {split_col} group inside a body site to test.")
