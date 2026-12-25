import numpy as np, pandas as pd, plotly.express as px, streamlit as st
import lib

st.set_page_config(page_title="Dataset details", layout="wide")
st.title("Dataset details")
st.caption("What is in each table, how complete it is, and how the samples are spread over body sites and donors. "
           "Everything here is computed from the files in `data/`.")
lib.need_data()
asv, meta = lib.load_asv(), lib.load_meta()
cnt, tax = lib.load_taxa()
site_cols = [c for c in meta.columns if meta[c].nunique() <= 12]
site_col = st.sidebar.selectbox("Body-site column", site_cols, index=lib.default_site_index(site_cols), key="site_col")
id_col = "Pack_ID" if "Pack_ID" in meta.columns else None

# ------------------------------------------------------------------ 1. the tables
st.subheader("1. The three tables")
reads = asv.sum(axis=1)
sparsity = 100 * (asv.values == 0).mean()
c = st.columns(3)
with c[0]:
    st.markdown("**ASV table** (`ASV_table.csv`)")
    st.write(f"{asv.shape[0]:,} samples × {asv.shape[1]:,} ASVs")
    st.write(f"{int(reads.sum()):,} reads in total")
    st.write(f"Reads per sample: min {int(reads.min()):,} · median {int(reads.median()):,} · max {int(reads.max()):,}")
    st.write(f"{sparsity:.1f}% of cells are zero (most ASVs are absent from most samples)")
with c[1]:
    st.markdown("**Metadata** (`metadata.csv`)")
    st.write(f"{meta.shape[0]:,} samples × {meta.shape[1]} columns")
    if id_col:
        st.write(f"{meta[id_col].nunique()} individuals ({id_col})")
    st.write(f"{int(meta.isna().any(axis=1).sum())} samples have at least one missing value")
with c[2]:
    st.markdown("**Taxa table** (`taxa_counts.csv`)")
    if cnt is None:
        st.write("Not found. Copy `merged_level-7.csv` into `data/` and save it as `taxa_counts.csv`.")
    else:
        st.write(f"{cnt.shape[0]:,} samples × {cnt.shape[1]:,} taxa (level 7)")
        ranks = lib.taxa_ranks(tax)
        st.write("Taxa per level: " + ", ".join(f"{r} {tax[r].replace('', np.nan).nunique()}" for r in ranks))
        st.write(f"Species-level labels: {100 * tax['Species'].replace('', np.nan).notna().mean():.0f}% of taxa"
                 if "Species" in tax.columns else "")
a, m = set(asv.index), set(meta.index)
only_asv, only_meta = sorted(a - m), sorted(m - a)
if only_asv or only_meta:
    st.warning(f"{len(only_asv)} samples are in the ASV table but not the metadata, and {len(only_meta)} are in the "
               "metadata but not the ASV table. Pages only use samples present in both.")
else:
    st.success("Sample IDs match exactly between the ASV table and the metadata.")

# ------------------------------------------------------------------ 2. metadata columns
st.subheader("2. Metadata columns")
rows = []
for col in meta.columns:
    s = meta[col]
    ex = ", ".join(map(str, s.dropna().astype(str).unique()[:4]))
    rows.append({"Column": col, "Type": "number" if pd.api.types.is_numeric_dtype(s) else "text",
                 "Distinct values": s.nunique(), "Missing %": round(100 * s.isna().mean(), 1), "Examples": ex})
colinfo = pd.DataFrame(rows)
st.dataframe(colinfo, hide_index=True, use_container_width=True)
st.download_button("Download column summary (CSV)", colinfo.to_csv(index=False).encode(), "metadata_columns.csv")
with st.expander("First rows of the metadata"):
    st.dataframe(meta.head(30), use_container_width=True)

# ------------------------------------------------------------------ 3. one column in detail
st.subheader("3. Look at one column")
pick = st.selectbox("Column", [c for c in meta.columns if meta[c].nunique() <= 60], key="detail_col",
                    index=0)
s = meta[pick]
if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
    st.write(s.describe().round(2).to_frame().T)
    fig = px.histogram(meta, x=pick, color=site_col if pick != site_col else None, nbins=30, barmode="overlay")
else:
    order = lib.natural_order(s)
    t = meta.assign(**{pick: s.astype(object).where(s.notna(), "(missing)")})
    fig = px.histogram(t, x=pick, color=site_col if pick != site_col else None, barmode="group",
                       category_orders={pick: order + (["(missing)"] if s.isna().any() else [])})
    fig.update_layout(yaxis_title="samples")
    if pick != site_col:
        st.markdown("Samples per level and body site:")
        st.dataframe(pd.crosstab(t[pick], t[site_col]).reindex(order + (["(missing)"] if s.isna().any() else [])),
                     use_container_width=True)
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ 4. donors
if id_col:
    st.subheader("4. Individuals (donors) and body sites")
    per = meta.groupby(id_col).size()
    sites = meta.groupby(id_col)[site_col].apply(lambda x: " + ".join(sorted(x.dropna().astype(str).unique())))
    c1, c2, c3 = st.columns(3)
    c1.metric("Individuals", f"{len(per)}")
    c2.metric("Samples per individual (median)", f"{int(per.median())}")
    nsites = meta[site_col].nunique()
    c3.metric(f"Individuals with all {nsites} sites",
              f"{int((meta.groupby(id_col)[site_col].nunique() == nsites).sum())}")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(per.rename("samples").reset_index(), x="samples", nbins=max(int(per.max()), 5),
                                     title="Samples per individual"), use_container_width=True)
    with right:
        combo = sites.value_counts().rename_axis("Body sites sampled").reset_index(name="Individuals")
        st.markdown("**Which body sites each individual contributed**")
        st.dataframe(combo, hide_index=True, use_container_width=True)
    st.caption("Samples from the same individual are not independent. This is why the machine-learning page holds out "
               "whole individuals when it tests a model.")

# ------------------------------------------------------------------ 5. depth by site
st.subheader("5. Sequencing depth by body site")
d = reads.rename("reads").to_frame().join(meta[[site_col]], how="inner")
st.dataframe(d.groupby(site_col)["reads"].describe().round(0).astype(int), use_container_width=True)
st.plotly_chart(px.box(d, x=site_col, y="reads", color=site_col, points="outliers", log_y=True,
                       color_discrete_map=lib.color_map(d[site_col].dropna().unique())).update_layout(showlegend=False),
                use_container_width=True)

# ------------------------------------------------------------------ 6. top features
st.subheader("6. Most common ASVs and taxa")
tab1, tab2 = st.tabs(["ASVs", "Taxa"])
with tab1:
    prev = (asv > 0).mean() * 100
    top = pd.DataFrame({"Total reads": asv.sum(), "% of all reads": 100 * asv.sum() / asv.values.sum(),
                        "Found in % of samples": prev}).sort_values("Total reads", ascending=False).head(25)
    st.dataframe(top.round(2), use_container_width=True)
    st.caption("ASV IDs are 32-character hashes of the DNA sequence. They get readable names once a taxonomy file is "
               "available for the ASV table.")
with tab2:
    if cnt is None:
        st.info("Needs `taxa_counts.csv`.")
    else:
        rk = st.selectbox("Level", lib.taxa_ranks(tax), index=lib.taxa_ranks(tax).index("Genus") if "Genus" in tax.columns else 0)
        by = lib.taxa_by_rank(rk, 0)
        by = by.drop(columns=[x for x in ["Unclassified"] if x in by.columns])
        t = pd.DataFrame({"% of classified reads": 100 * by.sum() / by.values.sum(),
                          "Found in % of samples": (by > 0).mean() * 100}).sort_values("% of classified reads", ascending=False)
        st.dataframe(t.head(25).round(2), use_container_width=True)
