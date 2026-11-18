"""SAM permutation-FDR calibration and fast grouped moments.

``compute_sam_fdr`` is the q-value layer behind ``qval_l2_sam``. It computes a SAM
(significance analysis of microarrays; PNAS 98:5116, 2001, doi:10.1073/pnas.091062498)
z-score per perturbation and a pooled permutation FDR without a pi0 estimate. The q-values are
the running minimum of the FDR over thresholds (PNAS 100:9440, 2003,
doi:10.1073/pnas.1530509100). Changing the threshold sweep or tie handling changes every
q-value. tests/test_stats.py pins the current values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def grouped_mean_std_fast(X, X2, group_codes, n_groups):
    """Per-group mean and (ddof=1) std over rows of ``X`` via a sparse one-hot matmul.

    Parameters
    ----------
    X, X2 : ndarray (n_cells, n_genes)
        Feature matrix and its element-wise square (``X2 = X * X``).
    group_codes : ndarray (n_cells,)
        Integer group id in ``[0, n_groups)`` for each cell.
    n_groups : int

    Returns
    -------
    mean, std : ndarray (n_groups, n_genes)
    counts : ndarray (n_groups,)
    """
    n_cells = X.shape[0]
    G = sp.csr_matrix(
        (np.ones(n_cells, dtype=np.float64),
         (np.asarray(group_codes), np.arange(n_cells))),
        shape=(n_groups, n_cells),
    )
    counts = np.asarray(G.sum(axis=1)).ravel()
    S1 = G @ X
    S2 = G @ X2
    denom = counts[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S1 / denom
        var = (S2 - (S1 * S1) / denom) / (denom - 1.0)
    var = np.clip(var, 0.0, None)
    std = np.sqrt(var)
    return mean, std, counts


def grouped_mean_std_streaming(X, group_codes, n_groups, block_size=8192):
    """Per-group mean/std over rows of ``X`` **without materializing ``X2``**.

    Numerically equivalent to :func:`grouped_mean_std_fast`, but accumulates the group
    sums ``S1`` and sum-of-squares ``S2`` over row-blocks so peak extra memory is one
    ``block_size``-row block rather than a full ``n_cells x n_genes`` square. ``X`` may be
    sparse (CSR) or dense. The squares are formed per block and discarded. This is the
    engine of the package's ``low_memory`` mode, where ``X`` is also kept sparse and shared
    across threads. That lets datasets whose ``X + X2`` would exceed RAM run on a laptop.

    Returns dense ``float64`` ``mean, std`` and ``counts``, the same contract as the fast path.
    """
    n_cells, n_genes = X.shape
    group_codes = np.asarray(group_codes)
    S1 = np.zeros((n_groups, n_genes), dtype=np.float64)
    S2 = np.zeros((n_groups, n_genes), dtype=np.float64)
    for start in range(0, n_cells, block_size):
        stop = min(start + block_size, n_cells)
        m = stop - start
        Gb = sp.csr_matrix(
            (np.ones(m, dtype=np.float64),
             (group_codes[start:stop], np.arange(m))),
            shape=(n_groups, m),
        )
        # Densify the block first: sparse_G @ dense_block is the *fast* matmul kind. Doing
        # sparse @ sparse here (the block is ~50% dense) hits scipy's slow hashed SpGEMM and
        # is 10-50x slower for the near-dense result. One block is materialized at a time,
        # so peak memory stays ~ block_size x n_genes, not the full X2.
        Xb = X[start:stop]
        Xb = Xb.toarray() if sp.issparse(Xb) else np.asarray(Xb)
        S1 += Gb @ Xb
        S2 += Gb @ (Xb * Xb)
    counts = np.bincount(group_codes, minlength=n_groups).astype(np.float64)
    denom = counts[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S1 / denom
        var = (S2 - (S1 * S1) / denom) / (denom - 1.0)
    var = np.clip(var, 0.0, None)
    std = np.sqrt(var)
    return mean, std, counts


def compute_sam_fdr(master_df, metrics=("l2",), s0_percentile=5,
                    partition_col="cell_type"):
    """SAM-style permutation FDR from a long distance table.

    ``master_df`` columns: ``n_cells, <partition_col>, perturbation, <metric>, rep``
    (``rep == 1`` is the observed value; ``rep != 1`` are the permutation nulls).

    Returns ``(df, s0_values)`` where ``df`` has, per ``(n_cells, <partition_col>,
    perturbation)``: ``z_<m>, z_no_s0_<m>, null_mean_<m>, null_std_<m>,
    qval_<m>_sam`` for each metric, and ``s0_values`` the s0 used per
    ``(n_cells, partition level, metric)``.
    """
    metrics = list(metrics)
    observed = master_df[master_df["rep"] == 1]
    null = master_df[master_df["rep"] != 1]

    rows = []
    s0_values = {}

    for (nc, ctype), obs_group in observed.groupby(["n_cells", partition_col]):
        null_group = null[(null["n_cells"] == nc) & (null[partition_col] == ctype)]

        for metric in metrics:
            if metric not in obs_group.columns or metric not in null_group.columns:
                continue

            d_obs = obs_group.set_index("perturbation")[metric]

            null_pivot = null_group.pivot_table(
                index="rep", columns="perturbation", values=metric, aggfunc="first"
            )
            common_perts = d_obs.index.intersection(null_pivot.columns)
            if len(common_perts) == 0:
                continue
            d_obs = d_obs.loc[common_perts]
            null_pivot = null_pivot[common_perts]

            null_mean = null_pivot.mean(axis=0)
            null_std = null_pivot.std(axis=0, ddof=1)

            s0 = np.percentile(null_std.dropna().values, s0_percentile)
            s0_values[(nc, ctype, metric)] = s0

            z_obs = (d_obs - null_mean) / (null_std + s0)
            z_obs_no_s0 = (d_obs - null_mean) / (null_std + 1e-10)
            z_null = (null_pivot - null_mean) / (null_std + s0)

            thresholds = np.sort(z_obs.dropna().values)[::-1]

            fdr_at_t = np.empty(len(thresholds))
            for i, t in enumerate(thresholds):
                R_t = np.sum(z_obs.values >= t)
                V_per_perm = (z_null.values >= t).sum(axis=1)
                V_hat = V_per_perm.mean()
                fdr_at_t[i] = V_hat / max(R_t, 1)

            # q-value monotonization: q_(i) = min_{j>=i} FDR(t_j), thresholds desc.
            fdr_monotone = np.minimum.accumulate(fdr_at_t[::-1])[::-1]
            fdr_monotone = np.clip(fdr_monotone, 0, 1)

            qvals = pd.Series(np.nan, index=common_perts)
            for pert in common_perts:
                z_i = z_obs.loc[pert]
                if np.isnan(z_i):
                    continue
                idx = np.searchsorted(-thresholds, -z_i, side="left")
                idx = min(idx, len(fdr_monotone) - 1)
                qvals.loc[pert] = fdr_monotone[idx]

            for pert in common_perts:
                rows.append({
                    "n_cells": nc,
                    partition_col: ctype,
                    "perturbation": pert,
                    f"z_{metric}": z_obs.get(pert, np.nan),
                    f"z_no_s0_{metric}": z_obs_no_s0.get(pert, np.nan),
                    f"null_mean_{metric}": null_mean.get(pert, np.nan),
                    f"null_std_{metric}": null_std.get(pert, np.nan),
                    f"qval_{metric}_sam": qvals.get(pert, np.nan),
                })

    if not rows:
        return pd.DataFrame(), s0_values

    df = pd.DataFrame(rows)
    key_cols = ["n_cells", partition_col, "perturbation"]
    df = df.groupby(key_cols, as_index=False).first()
    return df, s0_values
