import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from scipy import stats
import lib

st.set_page_config(page_title="Body site comparison", layout="wide")
st.title("Body site comparison")
lib.need_data()
counts, m, site_col, dropped = lib.sidebar()
cmap = lib.color_map(m[site_col].dropna().unique())
has_ind = "Pack_ID" in m
split_opts = ["(none)"] + [c for c in lib.factor_options(m, 20) if c != site_col]
split_col = st.sidebar.selectbox("Also split by (optional)", split_opts,
                                 help="Adds another variable such as Sex or Country. Alpha diversity is then shown as "
                                      "side-by-side boxes within each body site, with a test of that variable inside each "
                                      "site. In the beta tab it sets the marker shape and adds a PERMANOVA per body site.")
split_col = None if split_col == "(none)" else split_col
if split_col:
    split_levels = lib.natural_order(m[split_col].dropna())
    if m[split_col].isna().any():
        st.sidebar.caption(f"{int(m[split_col].isna().sum())} samples have no {split_col}; they are left out of the split views.")
tab_a, tab_b = st.tabs(["Alpha diversity (within a sample)", "Beta diversity (between samples)"])

# ------------------------------------------------------------------ ALPHA
with tab_a:
    st.caption("Alpha diversity = how diverse ONE sample is. Compare it across body sites.")
    alpha = lib.alpha_table(counts).join(m[[site_col] + (["Pack_ID"] if has_ind else [])])
    metric = st.selectbox("Metric", ["Observed ASVs", "Shannon", "Pielou evenness", "Simpson"])
    if split_col:
        alpha[split_col] = m.loc[alpha.index, split_col]
        fig = px.box(alpha.dropna(subset=[split_col]), x=site_col, y=metric, color=split_col, points="all",
                     category_orders={site_col: sorted(cmap), split_col: split_levels},
                     color_discrete_sequence=px.colors.qualitative.Safe)
    else:
        fig = px.box(alpha, x=site_col, y=metric, color=site_col, points="all",
                     color_discrete_map=cmap, category_orders={site_col: sorted(cmap)})
        fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    groups = [g[metric].dropna() for _, g in alpha.groupby(site_col) if len(g) > 2]
    if len(groups) > 1:
        h = stats.kruskal(*groups)
        st.write(f"**Overall test (Kruskal-Wallis):** H = {h.statistic:.2f}, p = {h.pvalue:.3g}")
    st.markdown("**Which sites differ? (Mann-Whitney, BH-adjusted)**")
    st.dataframe(lib.pairwise_mwu(alpha, metric, site_col).round(4), use_container_width=True)
    if has_ind:
        st.markdown("**Same individual at two sites (Wilcoxon signed-rank, BH-adjusted)**")
        st.caption("Samples from one person are not independent, so this is the fairer test.")
        st.dataframe(lib.paired_wilcoxon(alpha, metric, site_col, "Pack_ID").round(4), use_container_width=True)
    if split_col:
        st.markdown(f"**Does {split_col} matter inside each body site?**")
        rows = []
        for lv in sorted(cmap):
            d = alpha[(alpha[site_col] == lv)].dropna(subset=[split_col, metric])
            gl = [g for g in split_levels if (d[split_col] == g).sum() > 2]
            if len(gl) < 2: continue
            groups = [d.loc[d[split_col] == g, metric].to_numpy() for g in gl]
            rows.append({"Body site": lv, **{f"median {g}": float(np.median(x)) for g, x in zip(gl, groups)},
                         "Samples": int(sum(len(x) for x in groups)), "p": stats.kruskal(*groups).pvalue})
        t = pd.DataFrame(rows)
        if len(t):
            t["q (BH)"] = lib.bh(t["p"])
            st.dataframe(t.round(4), hide_index=True, use_container_width=True)
            st.caption(f"Kruskal-Wallis across {split_col} groups, run separately in each body site (two groups = "
                       "Mann-Whitney). Groups with 3 or fewer samples are skipped. q corrects across body sites.")
        else:
            st.info(f"Not enough samples per {split_col} group inside a body site to test.")
    st.download_button("Download alpha diversity (CSV)", alpha.to_csv().encode(), "alpha_diversity.csv")

# ------------------------------------------------------------------ BETA
with tab_b:
    st.caption("Beta diversity = how different two samples are. Samples close together in the plot have similar communities.")
    c1, c2, c3 = st.columns(3)
    metric = c1.radio("Distance", ["Bray-Curtis", "Jaccard (presence/absence)"], horizontal=True)
    perms = c2.select_slider("PERMANOVA permutations", [99, 499, 999], 499)
    dims = c3.radio("Plot", ["2D", "3D"], horizontal=True)
    D = lib.bray_curtis(counts) if metric.startswith("Bray") else lib.jaccard(counts)
    coords, expl = lib.pcoa(D, 3)
    pc = pd.DataFrame(coords, index=counts.index, columns=["PC1", "PC2", "PC3"]).join(m)
    lab = {f"PC{i+1}": f"PC{i+1} ({100*expl[i]:.1f}%)" for i in range(3)}
    kw = dict(color=site_col, hover_name=pc.index, labels=lab, color_discrete_map=cmap)
    if split_col:
        pc[split_col] = pc[split_col].astype(object).where(pc[split_col].notna(), "(missing)")
        kw["symbol"] = split_col
    fig = px.scatter(pc, x="PC1", y="PC2", **kw) if dims == "2D" else px.scatter_3d(pc, x="PC1", y="PC2", z="PC3", **kw)
    st.plotly_chart(fig, use_container_width=True)

    ok = m[site_col].notna().values
    g = m.loc[ok, site_col].values; Dm = D[np.ix_(ok, ok)]
    F, R2, p = lib.permanova(Dm, g, perms)
    st.write(f"**PERMANOVA (all samples):** pseudo-F = {F:.2f}, R² = {R2:.3f}, p = {p:.3g}  "
             f"(R² = share of community variation explained by body site)")
    if has_ind:
        F2, R22, p2 = lib.permanova(Dm, g, perms, strata=m.loc[ok, "Pack_ID"].values)
        st.write(f"**PERMANOVA (permuting within individual):** pseudo-F = {F2:.2f}, R² = {R22:.3f}, p = {p2:.3g}")
    H, pd_ = lib.dispersion_test(Dm, g)
    st.write(f"**Spread check (PERMDISP-like):** H = {H:.2f}, p = {pd_:.3g}")
    st.caption("If the spread check is also significant, PERMANOVA may be picking up differences in spread, not just location.")
    rows = []; levels = sorted(pd.unique(g))
    for i, a in enumerate(levels):
        for b in levels[i + 1:]:
            ix = np.isin(g, [a, b]); f, r2, pp = lib.permanova(Dm[np.ix_(ix, ix)], g[ix], perms)
            rows.append({"A": a, "B": b, "pseudo-F": f, "R2": r2, "p": pp})
    pw = pd.DataFrame(rows)
    if len(pw): pw["q (BH)"] = lib.bh(pw["p"])
    st.markdown("**Pairwise PERMANOVA**"); st.dataframe(pw.round(4), use_container_width=True)

    if split_col:
        st.markdown(f"**Does {split_col} matter inside each body site? (PERMANOVA per site)**")
        rows = []
        for lv in sorted(cmap):
            ix = ((m[site_col] == lv) & m[split_col].notna()).values
            gs = m.loc[ix, split_col].astype(str).values
            if ix.sum() < 10 or len(set(gs)) < 2: continue
            f, r2, pp = lib.permanova(D[np.ix_(ix, ix)], gs, perms)
            rows.append({"Body site": lv, "Samples": int(ix.sum()), "Groups": len(set(gs)), "pseudo-F": f, "R2": r2, "p": pp})
        t = pd.DataFrame(rows)
        if len(t):
            t["q (BH)"] = lib.bh(t["p"]); st.dataframe(t.round(4), hide_index=True, use_container_width=True)
            st.caption("R² = share of community variation explained by the variable inside that body site.")
        else:
            st.info("Not enough samples per group to test.")
