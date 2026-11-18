"""Is a covariate confounded with the perturbation labels, and what would stratifying cost?

pertscan's default null shuffles the per-cell perturbation label within a cell type, so a
null group is a random sample of individual cells. That is the right reference distribution
only if a real perturbation's cells also behave like a random sample. If a screen was built
such that a perturbation's cells came disproportionately from particular animals, libraries
or batches, the observed group carries a covariate-driven shift the null never reproduces,
the null under-covers, and the test runs liberal.

Restricted permutation fixes that. It shuffles *within* strata, so every null group inherits
the observed group's exact per-stratum composition and the covariate cancels from both arms
(``strata_column`` on :func:`pertscan.run_permutation_test`). But it is not free, and it is
not always possible, so this module answers three questions before you turn it on.

1. **Do you need it?** Are the labels more concentrated in the covariate's levels than a
   random draw of the same size would be? Referenced to pertscan's own shuffle, not to a
   chi-square distribution, because the statistic is sparse and skewed.
2. **Would it work?** A perturbation whose cells sit in strata containing nothing else has
   an immovable label. No permutation scheme can separate it from its stratum. That is a
   property of the design, not of the method, and it should be reported rather than
   silently returning a q-value.
3. **What does it cost?** Restricting the permutation shrinks the space of relabellings. If
   a perturbation admits fewer distinct arrangements than the requested replicate count,
   the null saturates and its q is falsely precise.

Nothing here decides anything. Choosing the strata and reading the result is the user's
call. This module only supplies the hints and warnings.

    from pertscan import assess_strata
    rep = assess_strata("screen.h5ad", cell_type_column="cell_type",
                        perturbation_column="gene_target", control_condition="NT",
                        strata_column="mouse")
    print(rep.summary())
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import strata as _strata

#: a stratum with fewer control cells than this cannot anchor a within-stratum comparison
DEFAULT_MIN_CONTROL_PER_STRATUM = 5

#: below this fraction of movable cells a perturbation is largely pinned to its strata
MOVABLE_WARN = 0.5


@dataclass
class StrataReport:
    """Per-perturbation and per-stratum diagnostics, plus human-readable warnings."""

    per_perturbation: pd.DataFrame
    per_stratum: pd.DataFrame
    warnings: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    def summary(self) -> str:
        p, lines = self.per_perturbation, []
        lines.append(f"pertscan strata diagnostics — blocking on {_strata.label(self.params.get('strata_column'))!r}, "
                     f"{len(p)} (cell type x perturbation) entries, "
                     f"{self.params.get('n_perm')} permutations")
        for ct, g in p.groupby("cell_type"):
            lines.append(f"\n  {ct}  ({len(g)} perturbations, "
                         f"{int(g['n_strata_present'].max())} strata present)")
            lines.append(f"    confounding      median z {g['z'].median():+.2f}, "
                         f"{(g['p_emp'] < 0.05).mean() * 100:.1f}% of perturbations more "
                         f"concentrated than a random draw at p<0.05 (5% expected)")
            lines.append(f"    strata spanned   median {g['eff_strata'].median():.1f} "
                         f"effective (of {int(g['n_strata_present'].max())})")
            if bool(g.get("nested_column", pd.Series([False])).any()):
                lines.append("    ** NESTED inside the perturbation — not a usable stratum, "
                             "see WARNINGS **")
            lines.append(f"    immovable        {int(g['immovable'].sum())} perturbation(s) "
                         f"cannot be permuted at all under these strata")
            lines.append(f"    low mobility     {int((g['movable_frac'] < MOVABLE_WARN).sum())} "
                         f"with <{MOVABLE_WARN:.0%} of cells in swappable strata")
            sat = int(g["saturated"].sum())
            lines.append(f"    permutation space  {sat} perturbation(s) admit fewer distinct "
                         f"arrangements than the requested replicates")
        if self.warnings:
            lines.append("\n  WARNINGS")
            lines.extend(f"    - {w}" for w in self.warnings)
        else:
            lines.append("\n  no warnings")
        return "\n".join(lines)


def _chi2_per_label(tab, p_pool):
    n = tab.sum(axis=1, keepdims=True)
    exp = n * p_pool[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(exp > 0, (tab - exp) ** 2 / np.maximum(exp, 1e-12), 0.0).sum(axis=1)


def _tab(lab, cov, n_lab, n_lev):
    return np.bincount(lab.astype(np.int64) * n_lev + cov,
                       minlength=n_lab * n_lev).reshape(n_lab, n_lev)


def _log10_arrangements(tab, stratum_sizes):
    """log10 of the number of distinct within-stratum placements of each label.

    Product over strata of C(n_s, n_{s,k}) — how many different cell sets this label could
    occupy if only it were shuffled. An upper bound on the resolution its q-value can have.
    """
    from scipy.special import gammaln
    n_s = stratum_sizes[None, :].astype(float)
    k = tab.astype(float)
    with np.errstate(invalid="ignore"):
        logc = (gammaln(n_s + 1) - gammaln(k + 1) - gammaln(np.maximum(n_s - k, 0) + 1))
    return np.nansum(logc, axis=1) / np.log(10.0)


def assess_strata(adata, *, perturbation_column, control_condition,
                  partition_column=None, cell_type_column=None,
                  strata_column, cell_types=None, min_cells_per_perturbation=40,
                  n_perm=999, n_reps=1000, seed=0,
                  min_control_per_stratum=DEFAULT_MIN_CONTROL_PER_STRATUM, verbose=True):
    """Assess ``strata_column`` as a stratification variable. Reads obs only, never ``.X``.

    Parameters mirror :func:`run_permutation_test` where they overlap. ``n_reps`` is the
    replicate count you intend to run, used only to judge whether the permutation space is
    large enough to support it.

    Returns a :class:`StrataReport`.
    """
    from .config import resolve_partition_column
    cell_type_column = resolve_partition_column(partition_column, cell_type_column)

    if isinstance(adata, (str, bytes)) or hasattr(adata, "__fspath__"):
        import anndata as ad
        adata = ad.read_h5ad(adata, backed="r")
    obs = adata.obs
    for col in (cell_type_column, perturbation_column):
        if col not in obs.columns:
            raise KeyError(f"column {col!r} not in obs")

    ct_all = obs[cell_type_column].astype(str).values
    pert_all = obs[perturbation_column].astype(str).values
    # one or several columns; several block on the COMBINATION of their levels, which is
    # exactly the set of cells the permutation would be confined to.
    cov_all = _strata.build(obs, strata_column)
    strata_label = _strata.label(strata_column)
    ctrl = str(control_condition)

    rng = np.random.default_rng(seed)
    rows, srows, warns = [], [], []
    cts = sorted(set(ct_all)) if cell_types is None else [str(c) for c in cell_types]

    for ct_name in cts:
        in_ct = ct_all == ct_name
        if not in_ct.any():
            continue
        # mirror the test's inclusion rule so the diagnostic describes what will be run
        vc = pd.Series(pert_all[in_ct]).value_counts()
        keep_labels = set(vc[vc >= min_cells_per_perturbation].index) | {ctrl}
        keep = in_ct & np.isin(pert_all, list(keep_labels))

        lab_names, lab = np.unique(pert_all[keep], return_inverse=True)
        cov_names, cov = np.unique(cov_all[keep], return_inverse=True)
        n_lab, n_lev = len(lab_names), len(cov_names)
        if n_lab < 2:
            continue
        if ctrl not in set(lab_names):
            warns.append(f"{ct_name}: no control cells ({ctrl!r}) — skipped")
            continue
        ctrl_i = int(np.where(lab_names == ctrl)[0][0])

        tab = _tab(lab, cov, n_lab, n_lev)
        stratum_sizes = tab.sum(axis=0)
        p_pool = stratum_sizes / stratum_sizes.sum()

        # --- (1) confounding: observed concentration vs pertscan's own shuffle ---
        obs_chi2 = _chi2_per_label(tab, p_pool)
        null = np.empty((n_perm, n_lab))
        for b in range(n_perm):
            null[b] = _chi2_per_label(_tab(rng.permutation(lab), cov, n_lab, n_lev), p_pool)
        mu, sd = null.mean(axis=0), null.std(axis=0, ddof=1)
        z = (obs_chi2 - mu) / np.where(sd > 0, sd, np.nan)
        p_emp = (1 + (null >= obs_chi2[None, :]).sum(axis=0)) / (n_perm + 1)

        # --- (2) mobility: can the label move at all, once permutation is restricted? ---
        # a cell is swappable if its stratum holds cells of some other label
        other = stratum_sizes[None, :] - tab
        movable = (tab * (other > 0)).sum(axis=1)
        # --- is the candidate NESTED inside the perturbation? ---
        # e.g. a guide id, which belongs to exactly one target by construction. Such a
        # column is part of the perturbation, not an experimental covariate, and cannot
        # stratify anything: every level holds one label, so no label can move. Detect it
        # explicitly, because the symptoms otherwise read as "hugely confounded, definitely
        # stratify" -- the exact opposite of the right advice.
        levels_with_choice = int(((tab > 0).sum(axis=0) > 1).sum())
        nested = levels_with_choice == 0
        n_cells = tab.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            movable_frac = np.where(n_cells > 0, movable / np.maximum(n_cells, 1), np.nan)

        # --- (3) permutation space under the restriction ---
        log10_arr = _log10_arrangements(tab, stratum_sizes)
        saturated = log10_arr < np.log10(max(n_reps, 2))

        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(n_cells[:, None] > 0, tab / np.maximum(n_cells[:, None], 1), 0.0)
        eff_strata = np.where((frac ** 2).sum(axis=1) > 0, 1.0 / (frac ** 2).sum(axis=1), np.nan)

        for k in range(n_lab):
            if k == ctrl_i:
                continue
            rows.append({
                "cell_type": ct_name, "perturbation": lab_names[k],
                "n_cells": int(n_cells[k]), "z": z[k], "p_emp": p_emp[k],
                "eff_strata": eff_strata[k],
                "n_strata_present": int((tab[k] > 0).sum()), "nested_column": nested,
                "movable_frac": movable_frac[k], "immovable": bool(movable[k] == 0),
                "log10_arrangements": log10_arr[k], "saturated": bool(saturated[k]),
            })

        n_ctrl_per_stratum = tab[ctrl_i]
        for j in range(n_lev):
            srows.append({"cell_type": ct_name, "stratum": cov_names[j],
                          "n_cells": int(stratum_sizes[j]),
                          "n_control": int(n_ctrl_per_stratum[j])})

        # --- warnings, phrased so the user can act on them ---
        if nested:
            warns.append(
                f"{ct_name}: {strata_label!r} is NESTED inside the perturbation — every one "
                f"of its {n_lev} levels contains a single perturbation label. It is part of "
                "the perturbation (a guide id, a replicate of the label), not an experimental "
                "covariate, so it cannot be used as a stratum: no label can move and the test "
                "would be powerless. Pick a covariate that varies WITHIN perturbations "
                "(animal, library, batch).")
        n_imm = int((movable == 0).sum()) - int(movable[ctrl_i] == 0)
        if n_imm > 0 and not nested:
            warns.append(
                f"{ct_name}: {n_imm} perturbation(s) are IMMOVABLE under {strata_label!r} — "
                "their strata contain no other cells, so no permutation can separate them "
                "from the stratum. This is a property of the design; those perturbations "
                "cannot be tested under this stratification.")
        # Subtract the control row only when it is in the low-mobility set, as the two
        # neighbouring counts do. The control is usually mobile, and then it is not in the
        # count to begin with.
        n_low = int((movable_frac < MOVABLE_WARN).sum()) - int(movable_frac[ctrl_i] < MOVABLE_WARN)
        if n_low > 0 and not nested:
            warns.append(
                f"{ct_name}: {n_low} perturbation(s) have <{MOVABLE_WARN:.0%} of cells in "
                "swappable strata — testable, but with reduced power, since the label can "
                "only move within a small pool.")
        n_sat = int(saturated.sum()) - int(saturated[ctrl_i])
        if n_sat > 0 and not nested:
            warns.append(
                f"{ct_name}: {n_sat} perturbation(s) admit fewer than n_reps={n_reps} "
                "distinct arrangements; their null saturates and the q-value is more "
                "precise-looking than it is.")
        thin = int((n_ctrl_per_stratum < min_control_per_stratum).sum())
        if thin > 0 and not nested:
            warns.append(
                f"{ct_name}: {thin} of {n_lev} strata hold <{min_control_per_stratum} "
                "control cells; within-stratum comparisons there rest on very few controls.")
        frac_conf = float((p_emp < 0.05).mean())
        if frac_conf > 0.15 and not nested and movable_frac[movable_frac == movable_frac].mean() > 0:
            warns.append(
                f"{ct_name}: {frac_conf:.0%} of perturbations are more concentrated in "
                f"{strata_label!r} than a random draw (5% expected) — stratifying is "
                "likely worth it.")

    rep = StrataReport(
        per_perturbation=pd.DataFrame(rows), per_stratum=pd.DataFrame(srows),
        warnings=warns,
        params={"strata_column": strata_column, "n_perm": n_perm, "n_reps": n_reps,
                "min_cells_per_perturbation": min_cells_per_perturbation,
                "min_control_per_stratum": min_control_per_stratum, "seed": seed},
    )
    if verbose:
        print(rep.summary(), flush=True)
    return rep
