"""Who gets which cells: the probe design and the disjoint arm partition.

A screen is a list of :class:`Probe` -- the design is EXPLICIT, not implied by a crossing rule.
``cross_probes`` builds the usual full factorial, but the caller can hand any list, which is what
makes mixed-sparsity or mixed-penetrance screens expressible.

ORDER IS LOAD-BEARING. The ``genes`` and ``penetrance`` RNG streams are consumed once per probe,
in list order, so sorting or de-duplicating a probe list silently changes every dataset. Keep the
caller's order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Probe:
    """One planted pseudo-perturbation."""
    n_cells: int
    n_affected_genes: int
    log2fc: float
    #: ``None`` -> use the screen-level default
    penetrance: float | None = None
    #: ``None`` -> ``name_format.format(arm_index)``
    name: str | None = None


def cross_probes(*, log2fc, n_affected_genes, n_cells, penetrance=None):
    """Full factorial over the three axes.

    The nesting ``for lam ... for S ... for n`` must not change: it is the order the ``genes``
    and ``penetrance`` streams are drawn in, so it fixes which seed gives which screen.
    """
    return [Probe(n_cells=int(n), n_affected_genes=int(S), log2fc=float(lam),
                  penetrance=penetrance)
            for lam in log2fc for S in n_affected_genes for n in n_cells]


def read_probes_tsv(path):
    """Explicit probe table: columns n_cells, n_affected_genes, log2fc[, penetrance, name]."""
    d = pd.read_csv(path, sep="\t")
    missing = {"n_cells", "n_affected_genes", "log2fc"} - set(d.columns)
    if missing:
        raise ValueError(f"{path}: probe table missing columns {sorted(missing)}")
    return [Probe(n_cells=int(r.n_cells), n_affected_genes=int(r.n_affected_genes),
                  log2fc=float(r.log2fc),
                  penetrance=(float(r.penetrance) if "penetrance" in d.columns
                              and not pd.isna(r.penetrance) else None),
                  name=(str(r.name) if "name" in d.columns and not pd.isna(r.name) else None))
            for r in d.itertuples()]


def plan_sizes(n_pool, n_control, planted_sizes, null_probe_sizes, empirical_sizes, rng):
    """Choose every pseudo-perturbation's cell count.

    Three roles, and they are not interchangeable:

    - ``planted``      -- the only arms carrying an effect; they measure POWER.
    - ``null_probe``   -- no effect, sizes pinned to the same sizes as the probes. These
      measure whether the FALSE-call rate depends on n. A real size distribution is often
      too narrow to answer that on its own.
    - ``realistic``    -- no effect, sizes drawn from the real distribution. They are never
      measured directly. They exist so that the POOLED null, and with it every q-value the
      probes are scored against, resembles the real screen.

    Returns a list of (role, n_cells) filling the pool without exceeding it.
    """
    plan = [("planted", int(n)) for n in planted_sizes]
    plan += [("null_probe", int(n)) for n in null_probe_sizes]
    used = n_control + sum(n for _, n in plan)
    if used > n_pool:
        raise ValueError(f"control + planted + null probes need {used:,} cells but the pool "
                         f"has {n_pool:,}")
    budget = n_pool - used
    emp = np.asarray(empirical_sizes, dtype=int)
    # Draw realistic-null sizes until the budget cannot take another. Retry a few times on an
    # oversized draw instead of stopping outright: a single unlucky large draw would otherwise
    # strand a few hundred cells AND make K vary more across seeds, and K sets the resolution
    # of the pooled null that every q-value is read against.
    misses = 0
    while misses < 25 and budget >= int(emp.min()):
        n = int(rng.choice(emp))
        if n > budget:
            misses += 1
            continue
        plan.append(("realistic", n))
        budget -= n
        misses = 0
    return plan


def assign_arms(n_pool, n_control, plan, rng, *, control_name, name_format,
                probe_names=None):
    """Partition cell indices disjointly into the control arm and each pseudo-perturbation.

    Returns (arm_of_cell, names) where arm 0 is control. Cells left over -- the remainder
    too small to make another realistic null -- are marked -1 and MUST be dropped by the
    caller; leaving them in would silently swell whichever arm they fell into.
    """
    perm = rng.permutation(n_pool)
    arm = np.full(n_pool, -1, dtype=np.int32)
    arm[perm[:n_control]] = 0
    names = [control_name]
    cur = n_control
    for j, (role, n) in enumerate(plan, start=1):
        if cur + n > n_pool:
            raise ValueError(f"arm {j} ({role}, {n} cells) does not fit the pool")
        arm[perm[cur:cur + n]] = j
        nm = (probe_names or {}).get(j)
        names.append(nm if nm else name_format.format(j))
        cur += n
    return arm, names

