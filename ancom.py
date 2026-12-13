"""ANCOM (Mandal et al. 2015), copied unchanged from the soil dashboard's diversity.py."""
import numpy as np
import pandas as pd
from scipy.stats import kruskal


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Minimal BH FDR correction (avoids a statsmodels dependency)."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    bh = ranked * n / (np.arange(n) + 1)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0, 1)
    out = np.empty(n)
    out[order] = bh
    return out


def ancom(counts: pd.DataFrame, grouping: pd.Series, alpha: float = 0.05,
          w_threshold: float = 0.7, pseudocount: float = 1.0) -> pd.DataFrame:
    """
    ANCOM (Mandal et al. 2015), as used for differential-abundance testing
    in both papers. For each taxon i, tests the log-ratio log(x_i / x_j)
    against every other taxon j across groups (Kruskal-Wallis), BH-corrects
    the resulting p-values across all j, and counts how many come out
    significant -- that count is taxon i's "W statistic". Taxa with
    W >= w_threshold * (n_taxa - 1) are declared differentially abundant.

    `counts` should be a wide sample x taxon table of raw (ideally
    rarefied) counts, aligned by index to `grouping` (a Series of group
    labels, e.g. Season or Stage).

    Returns a DataFrame indexed by taxon with columns: W, n_taxa_compared,
    detected (bool).
    """
    grouping = grouping.loc[counts.index]
    taxa = counts.columns.to_numpy()
    n_taxa = len(taxa)
    mat = counts.to_numpy(dtype=float) + pseudocount
    log_mat = np.log(mat)

    groups = grouping.to_numpy()
    unique_groups = np.unique(groups)
    group_idx = [np.where(groups == g)[0] for g in unique_groups]

    W = np.zeros(n_taxa)
    for i in range(n_taxa):
        pvals = np.empty(n_taxa - 1)
        k = 0
        for j in range(n_taxa):
            if i == j:
                continue
            log_ratio = log_mat[:, i] - log_mat[:, j]
            samples_by_group = [log_ratio[idx] for idx in group_idx]
            try:
                _, p = kruskal(*samples_by_group)
            except ValueError:
                p = 1.0
            pvals[k] = p
            k += 1
        adj = _benjamini_hochberg(pvals)
        W[i] = int((adj < alpha).sum())

    detected = W >= w_threshold * (n_taxa - 1)
    return pd.DataFrame({
        "taxon": taxa,
        "W": W.astype(int),
        "n_taxa_compared": n_taxa - 1,
        "W_ratio": W / (n_taxa - 1),
        "detected": detected,
    }).set_index("taxon").sort_values("W", ascending=False)