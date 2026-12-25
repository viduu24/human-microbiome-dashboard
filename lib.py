"""Shared loading + statistics for the human decomposition (body site) dashboard."""
import re
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
from scipy import stats

DATA = Path(__file__).parent / "data"
SITE_COL_DEFAULT = "Sample_Area"
SITE_CANDIDATES = ["Sample_Area", "Body_Site", "Sample_Site", "Site", "BodySite", "Body_site"]

def pick_site(cols):
    """Index of the most likely body-site column; prefers columns whose values look like Mouth/Nose/Rectum."""
    return default_site_index(cols)
ID_CANDIDATES = ["sample.id", "sample-id", "sample_id", "#SampleID", "index", "SampleID"]

# ---------------------------------------------------------------- loading
def _stamp(name):
    p = DATA / name
    return p.stat().st_mtime if p.exists() else 0.0

def load_asv():
    return _load_asv(_stamp("ASV_table.csv"))

def load_meta():
    return _load_meta(_stamp("metadata.csv"))

@st.cache_data(show_spinner=False)
def _load_asv(stamp):
    p = DATA / "ASV_table.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    return df.astype(np.int64)

_PMI48 = {"Less24": "1: up to 48 h", "25-48": "1: up to 48 h", "Less48": "1: up to 48 h",
          "49-72": "2: over 48 h", "More73": "2: over 48 h", "More48": "2: over 48 h"}

@st.cache_data(show_spinner=False)
def _load_meta(stamp):
    p = DATA / "metadata.csv"
    if not p.exists():
        return None
    m = pd.read_csv(p)
    idc = next((c for c in ID_CANDIDATES if c in m.columns), m.columns[0])
    m[idc] = m[idc].astype(str)
    m = m.drop_duplicates(idc).set_index(idc)
    m.index.name = "sample.id"
    # BroadPMI mixes fine bins (Less24, 25-48, 49-72, More73) with coarse ones (Less48, More48). The only split
    # every label agrees on is 48 hours, so add a clean two-level column built from it.
    if "BroadPMI" in m.columns and set(m["BroadPMI"].dropna().astype(str)) <= set(_PMI48):
        m["PMI_48h"] = m["BroadPMI"].map(lambda v: _PMI48.get(str(v)) if pd.notna(v) else None)
    return m

def load_taxa():
    """Level-7 taxon counts + taxonomy. Accepts either (a) taxa_counts.csv + taxa_taxonomy.csv from split_taxonomy.py,
    or (b) just the raw merged level-7 table saved as taxa_counts.csv (columns = full taxon strings; the taxonomy
    is then worked out from the column names). Re-reads if the files change."""
    return _load_taxa(_stamp("taxa_counts.csv"), _stamp("taxa_taxonomy.csv"))

_RANK_PREFIX = {"d": "Kingdom", "k": "Kingdom", "p": "Phylum", "c": "Class", "o": "Order", "f": "Family",
                "g": "Genus", "s": "Species"}
_RANKS = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]

def parse_taxon_string(label: str) -> dict:
    out = {r: None for r in _RANKS}
    for part in str(label).split(";"):
        part = part.strip()
        m = re.match(r"^([a-z])__(.*)$", part)
        if not m or m.group(1) not in _RANK_PREFIX:
            continue
        val = m.group(2).strip().strip("[]").strip()
        if val:
            out[_RANK_PREFIX[m.group(1)]] = val
    if out["Species"] and out["Genus"] and not out["Species"].startswith(out["Genus"]):
        out["Species"] = f"{out['Genus']} {out['Species']}"
    return out

@st.cache_data(show_spinner=False)
def _load_taxa(stamp_c, stamp_t):
    pc, pt = DATA / "taxa_counts.csv", DATA / "taxa_taxonomy.csv"
    if not pc.exists():
        return None, None
    c = pd.read_csv(pc)
    c = c.set_index(c.columns[0]); c.index = c.index.astype(str)
    meta = load_meta()
    if meta is not None and len(c.index.intersection(meta.index)) == 0 and len(c.columns.intersection(meta.index)) > 0:
        c = c.T                                   # file was taxa x samples: flip it
    if pt.exists():
        t = pd.read_csv(pt).set_index("taxon_id")
        keep = [col for col in c.columns if col in t.index]
    else:                                         # raw level-7 table: taxon columns look like 'k__Bacteria;p__...'
        keep = [col for col in c.columns if ";" in str(col) or str(col).startswith("Unassigned")]
        t = pd.DataFrame([parse_taxon_string(col) for col in keep], index=keep)
        t.index.name = "taxon_id"
    if not keep:
        return None, None
    c = c[keep].apply(pd.to_numeric, errors="coerce").fillna(0)
    return c, t

def default_site_index(cols):
    m = load_meta()
    for c in SITE_CANDIDATES:
        if c in cols: return list(cols).index(c)
    for i, c in enumerate(cols):          # any column whose values mention these sites
        v = " ".join(m[c].dropna().astype(str).unique()).lower()
        if "mouth" in v and "nose" in v: return i
    return 0

def have_data():
    return load_asv() is not None and load_meta() is not None

# ---------------------------------------------------------------- rarefaction
@st.cache_data(show_spinner="Rarefying...")
def rarefy(depth: int, seed: int = 1):
    """Subsample each sample WITHOUT replacement to `depth`; drop samples below depth."""
    asv = load_asv()
    tot = asv.sum(axis=1)
    keep = asv[tot >= depth]
    rng = np.random.default_rng(seed)
    out = np.zeros(keep.shape, dtype=np.int64)
    for i, row in enumerate(keep.values):
        nz = np.flatnonzero(row)
        out[i, nz] = rng.multivariate_hypergeometric(row[nz], depth)
    r = pd.DataFrame(out, index=keep.index, columns=keep.columns)
    return r.loc[:, r.sum() > 0], list(tot.index[tot < depth])

# ---------------------------------------------------------------- alpha
def alpha_table(counts: pd.DataFrame) -> pd.DataFrame:
    x = counts.values.astype(float)
    n = x.sum(1, keepdims=True)
    p = np.where(n > 0, x / n, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = -np.nansum(np.where(p > 0, p * np.log(p), 0), axis=1)
    obs = (x > 0).sum(1)
    pie = np.where(obs > 1, sh / np.log(np.maximum(obs, 2)), np.nan)
    simp = 1 - (p ** 2).sum(1)
    return pd.DataFrame({"Observed ASVs": obs, "Shannon": sh, "Pielou evenness": pie,
                         "Simpson": simp}, index=counts.index)

def bh(p):
    p = np.asarray(p, float); n = len(p)
    if n == 0: return p
    o = np.argsort(p); q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out

def pairwise_mwu(df, value, group):
    rows = []
    gs = sorted(df[group].dropna().unique())
    for i, a in enumerate(gs):
        for b in gs[i + 1:]:
            x, y = df.loc[df[group] == a, value].dropna(), df.loc[df[group] == b, value].dropna()
            if len(x) < 3 or len(y) < 3: continue
            u = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows.append({"A": a, "B": b, "n_A": len(x), "n_B": len(y),
                         "median_A": x.median(), "median_B": y.median(), "p": u.pvalue})
    r = pd.DataFrame(rows)
    if len(r): r["q (BH)"] = bh(r["p"])
    return r

def paired_wilcoxon(df, value, group, subject):
    """Same individual at two sites; only individuals with both."""
    rows = []
    gs = sorted(df[group].dropna().unique())
    piv = df.pivot_table(index=subject, columns=group, values=value, aggfunc="mean")
    for i, a in enumerate(gs):
        for b in gs[i + 1:]:
            d = piv[[a, b]].dropna()
            if len(d) < 5: continue
            diff = d[a] - d[b]
            p = 1.0 if (diff == 0).all() else stats.wilcoxon(d[a], d[b]).pvalue
            rows.append({"A": a, "B": b, "n_pairs": len(d), "median_A": d[a].median(),
                         "median_B": d[b].median(), "median diff (A-B)": diff.median(), "p": p})
    r = pd.DataFrame(rows)
    if len(r): r["q (BH)"] = bh(r["p"])
    return r

# ---------------------------------------------------------------- beta
def bray_curtis(counts: pd.DataFrame, relative=True) -> np.ndarray:
    x = counts.values.astype(float)
    if relative: x = x / x.sum(1, keepdims=True)
    n = x.shape[0]; D = np.zeros((n, n))
    for i in range(n):
        num = np.abs(x[i] - x).sum(1); den = (x[i] + x).sum(1)
        D[i] = np.where(den > 0, num / den, 0)
    return D

def jaccard(counts: pd.DataFrame) -> np.ndarray:
    b = (counts.values > 0).astype(float)
    inter = b @ b.T; s = b.sum(1)
    union = s[:, None] + s[None, :] - inter
    return 1 - np.where(union > 0, inter / union, 1)

def pcoa(D: np.ndarray, k=3):
    n = D.shape[0]; A = -0.5 * D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = J @ A @ J
    w, v = np.linalg.eigh(B); o = np.argsort(w)[::-1]; w, v = w[o], v[:, o]
    pos = w > 1e-9
    coords = v[:, :k] * np.sqrt(np.maximum(w[:k], 0))
    expl = w[:k] / w[pos].sum()
    return coords, expl

def permanova(D, groups, perms=499, seed=1, strata=None):
    """One-way PERMANOVA (Anderson 2001). `strata`: permute labels within these blocks
    (e.g. individual) so that repeated measures on one person are respected."""
    g = pd.Categorical(np.asarray(groups)).codes.astype(np.int64); n = len(g); k = int(g.max()) + 1
    if k < 2 or n <= k: return np.nan, np.nan, np.nan
    D2 = D ** 2
    def F(lab):
        sst = D2[np.triu_indices(n, 1)].sum() / n
        ssw = 0.0
        for j in range(k):
            idx = np.flatnonzero(lab == j); m = len(idx)
            if m > 1: ssw += D2[np.ix_(idx, idx)][np.triu_indices(m, 1)].sum() / m
        return ((sst - ssw) / (k - 1)) / (ssw / (n - k)), 1 - ssw / sst
    f0, r2 = F(g); rng = np.random.default_rng(seed); cnt = 0
    blocks = None if strata is None else pd.Series(np.asarray(strata)).groupby(np.asarray(strata)).indices
    for _ in range(perms):
        if blocks is None:
            gp = rng.permutation(g)
        else:
            gp = g.copy()
            for ix in blocks.values():
                gp[ix] = rng.permutation(g[ix])
        if F(gp)[0] >= f0: cnt += 1
    return f0, r2, (cnt + 1) / (perms + 1)

def dispersion_test(D, groups):
    """PERMDISP-style: distance of each sample to its group centroid (in PCoA space), Kruskal test."""
    coords, _ = pcoa(D, k=min(10, D.shape[0] - 1))
    g = np.asarray(groups); dist = np.zeros(len(g))
    for lv in np.unique(g):
        ix = g == lv; dist[ix] = np.linalg.norm(coords[ix] - coords[ix].mean(0), axis=1)
    samples = [dist[g == lv] for lv in np.unique(g) if (g == lv).sum() > 2]
    return stats.kruskal(*samples) if len(samples) > 1 else (np.nan, np.nan)

# ---------------------------------------------------------------- shared sidebar
def sidebar():
    """Depth slider + site column; returns (rarefied counts, meta aligned to it, site_col, dropped)."""
    meta = load_meta(); asv = load_asv()
    st.sidebar.header("Settings")
    cats = [c for c in meta.columns if meta[c].nunique() <= 12]
    site_col = st.sidebar.selectbox("Body-site column", cats,
                                    index=default_site_index(cats), key="site_col")
    depth = st.sidebar.slider("Rarefaction depth (reads)", 1000, 20000, 5000, 500, key="depth")
    counts, dropped = rarefy(depth)
    common = counts.index.intersection(meta.index)
    counts, m = counts.loc[common], meta.loc[common].copy()
    st.sidebar.caption(f"{len(counts)} samples kept, {len(dropped)} dropped (< {depth:,} reads)")
    return counts, m, site_col, dropped

SITE_COLORS = {"Mouth": "#1f77b4", "Nose": "#ff7f0e", "Rectum": "#2ca02c"}
def color_map(levels):
    pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    return {l: SITE_COLORS.get(l, pal[i % len(pal)]) for i, l in enumerate(sorted(levels))}

def need_data():
    if not have_data():
        st.error("Put `ASV_table.csv` and `metadata.csv` in the `data/` folder (see README).")
        st.stop()


# ---------------------------------------------------------------- ordering + taxa helpers (pages 3-7)
def natural_order(values):
    """Sort labels like '0-3 days', '4-7 days', '10 days' by the first number in them; plain text otherwise."""
    vals = [v for v in pd.unique(pd.Series(values).dropna())]
    def key(v):
        m = re.search(r"-?\d+(?:\.\d+)?", str(v))
        return (0, float(m.group()), str(v)) if m else (1, 0.0, str(v))
    return sorted(vals, key=key)

def factor_options(meta, max_levels=40):
    skip = {"BarcodeSequence", "LinkerPrimerSequence", "Description", "Pack_ID"}
    return [c for c in meta.columns if c not in skip and 2 <= meta[c].nunique() <= max_levels]

def default_factor(options):
    for c in ["PMI_48h", "BroadPMI", "FinePMI", "Season"]:
        if c in options:
            return options.index(c)
    return 0

@st.cache_data(show_spinner=False)
def _taxa_by_rank(rank, min_reads, stamp_c, stamp_t):
    cnt, tax = load_taxa()
    meta = load_meta()
    common = cnt.index.intersection(meta.index)
    cnt = cnt.loc[common]
    cnt = cnt[cnt.sum(axis=1) >= min_reads]
    lab = tax[rank].fillna("Unclassified").astype(str).replace({"": "Unclassified", "nan": "Unclassified"})
    by = cnt.T.groupby(lab.reindex(cnt.columns).values).sum().T
    return by

def taxa_by_rank(rank, min_reads=1000):
    """samples x taxa COUNTS at a rank (level-7 export), low-read samples dropped."""
    return _taxa_by_rank(rank, min_reads, _stamp("taxa_counts.csv"), _stamp("taxa_taxonomy.csv"))

def need_taxa():
    cnt, tax = load_taxa()
    if cnt is None:
        st.info("This page needs the level-7 table in the `data/` folder, saved as `taxa_counts.csv` "
                "(a copy of merged_level-7.csv is enough; `taxa_taxonomy.csv` is optional).")
        st.stop()
    return cnt, tax

def taxa_ranks(tax):
    return [r for r in ["Phylum", "Class", "Order", "Family", "Genus", "Species"] if r in tax.columns]

def site_selector(meta, key="site_col"):
    cols = [c for c in meta.columns if meta[c].nunique() <= 12]
    return st.sidebar.selectbox("Body-site column", cols, index=default_site_index(cols), key=key)
