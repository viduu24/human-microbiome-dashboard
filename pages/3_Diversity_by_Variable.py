import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from scipy import stats
import lib

st.set_page_config(page_title="Diversity by variable", layout="wide")
st.title("Diversity across PMI, season and other variables")
lib.need_data()
counts, m, site_col, dropped = lib.sidebar()
opts = lib.factor_options(m)
fac = st.selectbox("Variable", opts, index=lib.default_factor(opts),
                   help="BroadPMI / FinePMI = post-mortem interval (time since death). Levels are ordered by the first "
                        "number in each label, so check the order shown below the plot.")
opts2 = ["(none)"] + [o for o in opts if o != fac]
fac2 = st.selectbox("Second variable (optional)", opts2,
                    help="Adds a second factor to the graphs: alpha-diversity plots are coloured by it inside each body "
                         "site, and in the beta plot it sets the marker shape. The statistics tables still test the first "
                         "variable only.")
fac2 = None if fac2 == "(none)" else fac2
if fac2:
    order2 = lib.natural_order(m[fac2])
    st.caption("Second variable order: " + "  →  ".join(map(str, order2)))
order = lib.natural_order(m[fac]); rank_of = {v: i for i, v in enumerate(order)}
st.caption("Order used: " + "  →  ".join(map(str, order)))
sites = sorted(m[site_col].dropna().unique()); cmap = lib.color_map(sites)
tab_a, tab_b = st.tabs(["Alpha diversity", "Beta diversity"])

with tab_a:
    alpha = lib.alpha_table(counts).join(m[[site_col, fac] + ([fac2] if fac2 else [])])
    alpha = alpha.dropna(subset=[site_col, fac] + ([fac2] if fac2 else [])); alpha["_ord"] = alpha[fac].map(rank_of)
    metric = st.selectbox("Metric", ["Observed ASVs", "Shannon", "Pielou evenness", "Simpson"], key="a_metric")
    kind = st.radio("Plot", ["Box plot", "Mean ± SE"], horizontal=True)
    if kind == "Box plot":
        if fac2:
            fig = px.box(alpha, x=fac, y=metric, color=fac2, facet_col=site_col, points="all",
                         category_orders={fac: order, site_col: sites, fac2: order2},
                         color_discrete_sequence=px.colors.qualitative.Safe)
        else:
            fig = px.box(alpha, x=fac, y=metric, color=site_col, facet_col=site_col, points="all",
                         color_discrete_map=cmap, category_orders={fac: order, site_col: sites})
            fig.update_layout(showlegend=False)
    else:
        g = alpha.groupby([site_col, fac] + ([fac2] if fac2 else []))[metric].agg(["mean", "sem"]).reset_index()
        if fac2:
            fig = px.line(g, x=fac, y="mean", error_y="sem", color=fac2, facet_col=site_col, markers=True,
                          category_orders={fac: order, site_col: sites, fac2: order2}, labels={"mean": metric},
                          color_discrete_sequence=px.colors.qualitative.Safe)
        else:
            fig = px.line(g, x=fac, y="mean", error_y="sem", color=site_col, markers=True, color_discrete_map=cmap,
                          category_orders={fac: order, site_col: sites}, labels={"mean": metric})
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    st.plotly_chart(fig, use_container_width=True)
    rows = []
    for s_ in sites:
        d = alpha[alpha[site_col] == s_]
        groups = [x[metric].to_numpy() for _, x in d.groupby(fac) if len(x) > 2]
        kw = stats.kruskal(*groups).pvalue if len(groups) > 1 else np.nan
        rho = p = np.nan
        if d["_ord"].nunique() > 2:
            rho, p = stats.spearmanr(d["_ord"], d[metric])
        rows.append({"Body site": s_, "Samples": len(d), "Levels": d[fac].nunique(),
                     "Any difference (Kruskal p)": kw, "Trend with order (Spearman rho)": rho, "Trend p": p})
    t = pd.DataFrame(rows)
    for c in ("Any difference (Kruskal p)", "Trend p"):
        ok = t[c].notna()
        if ok.any(): t.loc[ok, c.replace(" p", " q (BH)").replace("(Kruskal p)", "(Kruskal q)")] = lib.bh(t.loc[ok, c])
    st.markdown("**Per body site**")
    st.dataframe(t.round(4), hide_index=True, use_container_width=True)
    st.caption("'Trend' asks whether diversity rises or falls steadily along the ordered levels; Kruskal asks "
               "whether any level differs. Only meaningful if the order above is the true order of the variable. "
               "Within a body site each person normally contributes one sample, so these tests are not repeated measures.")

with tab_b:
    c1, c2 = st.columns(2)
    scope = c1.selectbox("Samples", ["All body sites"] + sites)
    metric_b = c2.radio("Distance", ["Bray-Curtis", "Jaccard (presence/absence)"], horizontal=True, key="b_metric")
    keep = m[fac].notna() & (m[fac2].notna() if fac2 else True)
    if scope != "All body sites":
        keep &= m[site_col] == scope
    cc, mm = counts.loc[keep.reindex(counts.index, fill_value=False)], m.loc[keep & m.index.isin(counts.index)]
    mm = mm.loc[cc.index]
    if len(cc) < 10 or mm[fac].nunique() < 2:
        st.warning("Too few samples or levels for this selection."); st.stop()
    D = lib.bray_curtis(cc) if metric_b.startswith("Bray") else lib.jaccard(cc)
    coords, expl = lib.pcoa(D, 2)
    pc = pd.DataFrame(coords, index=cc.index, columns=["PC1", "PC2"]).join(mm[[fac, site_col] + ([fac2] if fac2 else [])])
    lab = {"PC1": f"PC1 ({100*expl[0]:.1f}%)", "PC2": f"PC2 ({100*expl[1]:.1f}%)"}
    fig = px.scatter(pc, x="PC1", y="PC2", color=fac, symbol=fac2 if fac2 else (site_col if scope == "All body sites" else None),
                     hover_name=pc.index, hover_data=[site_col], labels=lab, category_orders={fac: order},
                     color_discrete_sequence=px.colors.qualitative.Safe + px.colors.qualitative.Pastel)
    st.plotly_chart(fig, use_container_width=True)
    perms = st.select_slider("PERMANOVA permutations", [99, 499, 999], 499, key="b_perm")
    strata = mm["Pack_ID"].values if ("Pack_ID" in mm and scope == "All body sites") else None
    F, R2, p = lib.permanova(D, mm[fac].astype(str).values, perms, strata=strata)
    st.write(f"**PERMANOVA for {fac}** ({scope}{', permuting within individual' if strata is not None else ''}): "
             f"pseudo-F = {F:.2f}, R² = {R2:.3f}, p = {p:.3g}")
    H, pd_ = lib.dispersion_test(D, mm[fac].astype(str).values)
    st.write(f"**Spread check:** H = {H:.2f}, p = {pd_:.3g}")
    if scope == "All body sites":
        st.caption("Body site is a much bigger driver of community than most other variables, so with all sites pooled "
                   "the plot will separate by site first. Choose one body site to see the effect of the variable itself.")
