"""Which genes move, and in which direction.

Two design choices carry weight. Affected genes are drawn UNIFORMLY ACROSS EXPRESSION STRATA, so
expression level is held constant across the sparsity axis instead of confounded with it. And the
up/down split balances expression MASS, not gene count: expression is heavy-tailed, so equal
counts is not enough -- one highly expressed gene can outweigh hundreds, and a mass imbalance
shifts EVERY gene after ``normalize_total``.
"""
from __future__ import annotations

import numpy as np

#: a gene must be detected in at least this fraction of control cells to be a candidate target.
DEFAULT_MIN_DETECTION = 0.10
#: equal-count expression quantile bins used for stratified affected-gene sampling.
DEFAULT_N_STRATA = 20

def expression_strata(mu, eligible, n_strata):
    """Equal-count quantile bins of mean control expression, over eligible genes only."""
    order = eligible[np.argsort(mu[eligible], kind="stable")]
    return np.array_split(order, n_strata)


def draw_affected_genes(strata, n_genes, rng):
    """Draw ``n_genes`` uniformly ACROSS expression strata (equal share per stratum)."""
    per = n_genes // len(strata)
    rest = n_genes - per * len(strata)
    picked = []
    extra = rng.permutation(len(strata))[:rest]        # spread the remainder at random
    for i, s in enumerate(strata):
        take = per + (1 if i in extra else 0)
        if take > s.size:
            raise ValueError(f"stratum {i} has {s.size} eligible genes, need {take}; "
                             f"lower --n-affected-genes or --n-strata")
        picked.append(rng.choice(s, size=take, replace=False))
    return np.sort(np.concatenate(picked))


def balance_signs(genes, mu, rng):
    """Split genes into up/down with EQUAL COUNTS and near-equal summed expression.

    Walk the genes from most to least expressed, sending each to whichever side currently
    carries less mass, except that a side already holding half the genes is closed. Equal
    counts keep the design interpretable; equal mass is what actually protects library
    balance (see the module docstring).
    """
    genes = np.asarray(genes)
    order = genes[np.argsort(-mu[genes], kind="stable")]
    half = len(order) // 2
    sign = {}
    mass = [0.0, 0.0]                                 # [up, down]
    n = [0, 0]
    for g in order:
        if n[0] >= half + (len(order) % 2):
            side = 1
        elif n[1] >= half:
            side = 0
        else:
            side = 0 if mass[0] < mass[1] else 1
        sign[int(g)] = 1 if side == 0 else -1
        mass[side] += float(mu[g])
        n[side] += 1
    return sign, mass[0], mass[1]

