"""Blocking (stratification) variables.

A blocking variable is an ``obs`` column whose levels the permutation is confined to:
labels are shuffled only *within* a level, so every perturbation keeps its observed cell
count in each level and the variable cancels between the observed and permuted arms.

Several columns can be blocked on at once. Their blocks are the **combination** of the
levels, not the levels of each column separately. Blocking on ``mouse`` and ``batch``
holds each perturbation's count fixed in every (mouse, batch) cell, which pins both the
per-mouse and the per-batch composition as well as any interaction between them.
"""
from __future__ import annotations

#: Joins several blocking columns into one per-cell label. ASCII unit separator: it does
#: not occur in real obs values, so two distinct combinations cannot collide into one
#: block the way a printable separator ("_") could when a value already contains it.
SEP = "\x1f"


def as_columns(strata_column):
    """Normalize ``strata_column`` to ``None`` or a list of column names."""
    if strata_column is None:
        return None
    if isinstance(strata_column, str):
        return [strata_column]
    cols = [str(c) for c in strata_column]
    return cols or None


def build(obs, strata_column):
    """Per-cell block label from one or more ``obs`` columns.

    Returns ``None`` when no blocking column is given, otherwise an ``(n_cells,)`` array of
    strings. With several columns the label encodes the combination of their levels.
    """
    cols = as_columns(strata_column)
    if cols is None:
        return None
    missing = [c for c in cols if c not in obs.columns]
    if missing:
        raise KeyError(
            f"blocking column(s) not in obs: {missing}. Available: {list(obs.columns)[:20]}"
            f"{' ...' if len(obs.columns) > 20 else ''}")
    s = obs[cols[0]].astype(str)
    for c in cols[1:]:
        s = s.str.cat(obs[c].astype(str), sep=SEP)
    return s.values.copy()


def label(strata_column):
    """Human-readable name for one or more blocking columns."""
    cols = as_columns(strata_column)
    if not cols:
        return None
    return cols[0] if len(cols) == 1 else " x ".join(cols)


def pretty(value):
    """Display form of a single composite block label."""
    return str(value).replace(SEP, " | ")
