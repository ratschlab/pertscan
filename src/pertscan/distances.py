"""Distance between a perturbation and control.

pertscan computes one distance, the L2 distance between the perturbation's and the control's
centroids over the perturbation's selected genes.
"""
from __future__ import annotations

import numpy as np


def l2_centroid_on_means(mean, ctrl_group, group, gene_idx):
    """L2 distance between two group centroids over selected genes.

    ``||mean[group, gene_idx] - mean[ctrl_group, gene_idx]||``: the Euclidean norm of the
    difference between the perturbation's and the control's mean expression over its top-N
    genes.
    """
    diff = mean[group, gene_idx] - mean[ctrl_group, gene_idx]
    return float(np.linalg.norm(diff))


def l2_prefix_curve(mean, ctrl_group, group, sorted_idx, top_ns):
    """L2 centroid distance at several top-N cut-offs, from one score-sorted selection.

    ``sorted_idx`` must come from :func:`~pertscan.features.de_top_n_genes_sorted` (best
    gene first). Because the selections are nested prefixes, every cut-off is a prefix of
    one cumulative sum of squared centroid differences -- so N values beyond the first are
    essentially free.

    Equivalent to calling :func:`l2_centroid_on_means` once per N, up to floating-point
    reduction order: ``cumsum`` accumulates sequentially whereas ``np.linalg.norm`` may
    pairwise-reduce, so the two can differ in the last ulp. Compare with ``allclose``,
    never ``==``.

    Returns
    -------
    dict[int, float]  -- {n: L2 over the top-n genes}
    """
    diff = mean[group, sorted_idx] - mean[ctrl_group, sorted_idx]
    csum = np.cumsum(diff * diff)
    return {int(n): float(np.sqrt(csum[min(int(n), csum.size) - 1])) for n in top_ns}
