"""Binomial thinning of raw UMI counts, and the keep-probability matrix that drives it.

Thinning is exact for a Gamma-Poisson: if ``Y ~ NB(mu, r)`` and ``Y' | Y ~ Binomial(Y, tau)``
then ``Y' ~ NB(tau*mu, r)`` -- the rate moves by a known factor and the mean-variance relation
is preserved. ``tau`` is a keep-probability, so thinning can only REMOVE counts. That single
constraint shapes everything else here: up-regulating a gene for one perturbation is done by
DEPLETING it everywhere else, which is why ``build_tau`` is per (group, gene) rather than
per arm.
"""
from __future__ import annotations

import numpy as np

def build_tau(n_genes, effects, n_planted):
    """Per-(tau-group, gene) keep-probability.

    Row 0 is the background group -- control cells, every null perturbation's cells, and the
    escapers of every planted perturbation. Row j>0 holds the PENETRANT cells of planted
    perturbation j. That is the whole state space: tau depends on the cell only through which
    of these groups it belongs to, so this stays a (1 + n_planted) x n_genes array however
    many cells there are.
    """
    tau = np.ones((1 + n_planted, n_genes), dtype=np.float64)
    for j, gene, lam in effects:                       # j is the 1-based penetrant row
        tau[j, gene] *= 2.0 ** lam
        if lam > 0:                                    # exempt row j from the global thin
            tau[:, gene] *= 2.0 ** (-lam)
    tau /= tau.max(axis=0, keepdims=True)              # least-lossy; ratios unchanged
    return tau


def predict_library_loss(mu, tau_background):
    """Expected fraction of counts a background cell loses, before drawing anything."""
    total = float(mu.sum())
    return float((mu * (1.0 - tau_background)).sum() / total) if total > 0 else 0.0


# ---------------------------------------------------------------------------------------
# thinning
# ---------------------------------------------------------------------------------------

def thin_counts(counts, tau_group_of_cell, tau, rng, block_rows=4096):
    """Binomially thin a CSR count matrix, block-wise over rows.

    Only nonzero entries with tau < 1 are drawn, which is the bulk of the saving: most genes
    are untouched in most cells.
    """
    counts = counts.tocsr()
    n_cells = counts.shape[0]
    out = counts.copy()
    out.data = out.data.astype(np.int32, copy=True)
    for lo in range(0, n_cells, block_rows):
        hi = min(lo + block_rows, n_cells)
        s, e = counts.indptr[lo], counts.indptr[hi]
        if e == s:
            continue
        nnz_per_row = np.diff(counts.indptr[lo:hi + 1])
        grp = np.repeat(tau_group_of_cell[lo:hi], nnz_per_row)
        p = tau[grp, counts.indices[s:e]]
        m = p < 1.0
        if not m.any():
            continue
        vals = out.data[s:e]
        vals[m] = rng.binomial(vals[m].astype(np.int64), p[m]).astype(np.int32)
        out.data[s:e] = vals
    out.eliminate_zeros()
    return out


# ---------------------------------------------------------------------------------------
# ballast: a constant background library loss
# ---------------------------------------------------------------------------------------

def apply_ballast(tau, mu, target_library_loss, current_loss):
    """Scale the WHOLE tau matrix so background depth hits a target, leaving effects untouched.

    A scalar on tau cancels in every penetrant/background ratio ``tau[j,g] / tau[0,g]``, so every
    planted log2FC survives bit-for-bit while realised depth becomes a design constant. Composing
    two binomial thinnings is multiplicative, so this IS "thin everything again after planting",
    done in one draw.

    Depletion can only be ADDED (``c <= 1``), so the target must be at least the design's own
    loss.
    """
    if target_library_loss < current_loss - 1e-9:
        raise ValueError(
            f"target_library_loss {target_library_loss:.1%} is below this design's own depletion "
            f"{current_loss:.1%}; ballast can only ADD depletion. Raise the target to at least "
            f"the deepest design in the comparison.")
    c = (1.0 - target_library_loss) / (1.0 - current_loss)
    return tau * c, c
