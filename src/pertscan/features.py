"""Per-perturbation top-N gene selection via a SAM-moderated t-statistic.

For each non-control group vs control, rank genes by a SAM-moderated statistic
``d = logFC / (se + s0)`` on the log-normalized group means and keep the top-N by |d|.
By default s0 is the 5th percentile of the per-gene SEs of the comparison. Only gene
*selection* depends on this. The L2 distance is then computed on the selected genes' means.

``blocked`` removes specific genes from a group's candidate pool before ranking. Its main use is
excluding a perturbation's OWN target gene. It also carries the genes listed per perturbation
(see ``pertscan.exclusions``). Where the perturbation depletes its own transcript (CRISPRi, or
KO via NMD), that gene carries a large |d| and is all but certain to be selected. Part of the
distance then measures that the guide worked rather than any downstream consequence. The mask
must be applied identically to the permuted replicates. The null has to be built from the same
statistic as the observation, or the calibration is not comparable.
"""
from __future__ import annotations

import numpy as np


def _moderated_score(mean, std, counts, ctrl_group, k, mu_c, var_c, n_c,
                     gene_s0_percentile, signed):
    """SAM-moderated per-gene score for group ``k`` against control.

    Factored out so the single-N and sorted selectors rank on exactly the same statistic
    and cannot drift apart. The score does NOT depend on N -- that is what makes an
    N-sweep nearly free.
    """
    logfc = mean[k] - mu_c
    se = np.sqrt(std[k] ** 2 / max(counts[k], 1.0) + var_c / n_c)
    se = np.maximum(se, 1e-10)  # floor: sparse genes with std==0 (avoids inflated |t|)
    s0 = (np.percentile(se, gene_s0_percentile)  # per-comparison, across genes
          if gene_s0_percentile is not None else 0.0)
    d = logfc / (se + s0)
    score = d if signed else np.abs(d)
    return np.nan_to_num(score, nan=-np.inf)


def _apply_block(score, blocked, k):
    """Drop group k's blocked genes from contention by sending their score to -inf."""
    if blocked:
        idx = blocked.get(k)
        if idx is not None and len(idx):
            score = score.copy()
            score[idx] = -np.inf
    return score


def de_top_n_genes(mean, std, counts, ctrl_group, top_n, gene_s0_percentile=5,
                   signed=False, blocked=None):
    """Select the top-N genes for each non-control group.

    Parameters
    ----------
    mean, std : ndarray (n_groups, n_genes)
        Per-group mean and (ddof=1) std of log-normalized expression.
    counts : ndarray (n_groups,)
        Cells per group.
    ctrl_group : int
        Row index of the control group.
    top_n : int
        Number of genes to keep per group.
    gene_s0_percentile : float or None
        Percentile of the per-gene SE used as the SAM fudge factor ``s0``; None sets s0 to 0
        (unmoderated Welch t).
    signed : bool
        If False (default) rank by |d| (either direction); if True, by d (up-regulated).

    Returns
    -------
    dict[int, ndarray]  -- {group_index: array of selected gene indices}
    """
    n_groups, n_genes = mean.shape
    top_n = int(min(top_n, n_genes))
    mu_c = mean[ctrl_group]
    var_c = std[ctrl_group] ** 2
    n_c = max(counts[ctrl_group], 1.0)

    out = {}
    for k in range(n_groups):
        if k == ctrl_group:
            continue
        score = _moderated_score(mean, std, counts, ctrl_group, k, mu_c, var_c, n_c,
                                 gene_s0_percentile, signed)
        score = _apply_block(score, blocked, k)
        if top_n >= n_genes:
            idx = np.argsort(-score)
        else:
            idx = np.argpartition(-score, top_n - 1)[:top_n]
        out[k] = idx
    return out


def de_top_n_genes_sorted(mean, std, counts, ctrl_group, top_n, gene_s0_percentile=5,
                          signed=False, blocked=None):
    """Top-N genes per non-control group, returned in DESCENDING score order.

    Same statistic and same selection as :func:`de_top_n_genes`; the only difference is
    that the returned indices are ordered, which lets a caller read off every prefix
    ``[:m]`` for ``m <= top_n`` from one selection. Ordering matters because prefixes of a
    sorted array are guaranteed *nested*, whereas independent ``argpartition`` calls at
    different N can disagree on which of two tied genes they keep.

    The score is computed once per group and does not depend on N, so sweeping N costs only
    the sort -- this is what makes an N-sweep ~1% rather than ~Nx.

    Returns
    -------
    dict[int, ndarray]  -- {group_index: selected gene indices, best first}
    """
    n_groups, n_genes = mean.shape
    top_n = int(min(top_n, n_genes))
    mu_c = mean[ctrl_group]
    var_c = std[ctrl_group] ** 2
    n_c = max(counts[ctrl_group], 1.0)

    out = {}
    for k in range(n_groups):
        if k == ctrl_group:
            continue
        score = _moderated_score(mean, std, counts, ctrl_group, k, mu_c, var_c, n_c,
                                 gene_s0_percentile, signed)
        score = _apply_block(score, blocked, k)
        if top_n >= n_genes:
            idx = np.argsort(-score)
        else:
            part = np.argpartition(-score, top_n - 1)[:top_n]
            idx = part[np.argsort(-score[part])]     # sort only the retained N
        out[k] = idx
    return out
