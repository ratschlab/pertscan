"""The permutation null: shuffle perturbation labels within a cell type.

A within-cell-type label permutation is the exchangeability null. It preserves each
label's frequency (so per-(ct,pert) cell counts are invariant across reps) while
randomizing which cells carry which label. Shuffling *within* the cell type is essential,
because a global shuffle would let cell-type identity leak into the perturbation signal.
"""
from __future__ import annotations

import numpy as np


def shuffle_pert_labels_within_ct(pert_codes_ct, seed, ctrl_code, control_in_shuffle=True,
                                  strata=None):
    """Return a permuted copy of a cell-type's perturbation-code vector.

    Parameters
    ----------
    pert_codes_ct : ndarray (n_cells_ct,)
        Integer perturbation code per cell, already restricted to one cell type.
    seed : int
        RNG seed (the replicate index).
    ctrl_code : int
        Code of the control label.
    strata : ndarray (n_cells_ct,) or None
        If given, permute only within each stratum (restricted permutation), so each
        group keeps its observed per-stratum composition. Use when the perturbation
        labels are confounded with an experimental covariate; see
        :func:`pertscan.diagnostics.assess_strata`, which reports whether they are, which
        perturbations become immovable, and how much permutation space survives.
    control_in_shuffle : bool
        If True (default), control participates in the permutation (control cells can
        be relabeled and vice-versa). If False, control cells keep the control label and
        only non-control labels are permuted among non-control cells.
    """
    rng = np.random.default_rng(seed)
    if strata is None:
        if control_in_shuffle:
            return rng.permutation(pert_codes_ct)
        codes = np.asarray(pert_codes_ct).copy()
        nc_pos = np.where(codes != ctrl_code)[0]
        codes[nc_pos] = rng.permutation(codes[nc_pos])
        return codes

    # Restricted permutation: shuffle only *within* each stratum, so every group's
    # per-stratum cell composition is identical to the observed one and the covariate
    # cancels between the two arms. A stratum holding a single label is a no-op. The
    # label is pinned there, which `pertscan.diagnostics.assess_strata` reports up front.
    codes = np.asarray(pert_codes_ct).copy()
    strata = np.asarray(strata)
    # A 2-D strata would make np.argsort sort along the wrong axis and silently produce
    # meaningless block boundaries. Several blocking columns must be combined into one
    # per-cell label first (pertscan.strata.build does this).
    if strata.ndim != 1:
        raise ValueError(
            f"strata must be a 1-D per-cell array, got shape {strata.shape}. Combine "
            "several blocking columns with pertscan.strata.build(obs, [...]), or pass a "
            "list to strata_column and let pertscan do it.")
    if strata.shape[0] != codes.shape[0]:
        raise ValueError(
            f"strata has {strata.shape[0]} entries but there are {codes.shape[0]} cells")
    order = np.argsort(strata, kind="stable")
    bounds = np.flatnonzero(np.r_[True, strata[order][1:] != strata[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        pos = order[a:b]
        if not control_in_shuffle:
            pos = pos[codes[pos] != ctrl_code]
        if pos.size > 1:
            codes[pos] = codes[rng.permutation(pos)]
    return codes
