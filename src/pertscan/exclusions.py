"""Excluding listed genes from listed perturbations' candidate features.

``exclude_target_gene`` removes ONE gene per perturbation: the one whose name equals the
perturbation label. Some designs deplete more than that. CRISPRi can silence a gene next to the
target locus as well (a cis off-target; a bidirectional promoter is the usual cause), and some
screens report which targets do it. ``exclude_genes`` takes those pairs explicitly: each listed
gene is removed from the candidate features of the perturbation it is listed for, and of no
other.

The mask is applied exactly like the target-gene mask. It is keyed by group index and passed to
every replicate, permuted ones included, so the null is built from the same statistic as the
observation. The gene stays in the data and in every other perturbation's candidate pool.

With ``exclude_genes=None`` (the default) nothing here runs and the run's numbers are unaffected.

File format (tab-separated, one header line)::

    perturbation    gene
    TARGET_A        NEIGHBOUR_1
    TARGET_A        NEIGHBOUR_2
    TARGET_B        NEIGHBOUR_3

``perturbation`` is a value of the perturbation column and ``gene`` a ``var_name``, both matched
by exact string. An optional ``partition`` column restricts a row to one level of the partition
column; without it a row applies at every level. Any other column is ignored, so the file can
carry its own provenance (a source, a statistic). Rows are de-duplicated; a perturbation may be
listed several times. Listing a perturbation's own target gene is harmless (the masks are
unioned).
"""
from __future__ import annotations

import os

import numpy as np

REQUIRED_COLUMNS = ("perturbation", "gene")
PARTITION_COLUMN = "partition"


def read_exclude_genes_tsv(path):
    """Read an exclusion table -> ``{(partition or None, perturbation): tuple(genes)}``.

    Every value is read as a string with no NA parsing, so a gene called ``NA`` or ``None``
    stays a name. Raises ``ValueError`` on a missing required column, an empty perturbation or
    gene, or a file with no rows.
    """
    import pandas as pd

    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"exclude_genes file {path}: missing column(s) {missing}; the header "
                         f"must name {list(REQUIRED_COLUMNS)} (tab-separated), have {list(df.columns)}")
    if df.empty:
        raise ValueError(f"exclude_genes file {path}: no rows")
    cols = list(REQUIRED_COLUMNS) + ([PARTITION_COLUMN] if PARTITION_COLUMN in df.columns else [])
    df = df[cols].apply(lambda s: s.str.strip())
    bad = (df["perturbation"] == "") | (df["gene"] == "")
    if bad.any():
        raise ValueError(f"exclude_genes file {path}: {int(bad.sum())} row(s) with an empty "
                         f"perturbation or gene (first at data row {int(np.argmax(bad.values)) + 1})")
    out = {}
    for row in df.itertuples(index=False):
        part = getattr(row, PARTITION_COLUMN, "") if PARTITION_COLUMN in cols else ""
        key = (part if part != "" else None, row.perturbation)
        out.setdefault(key, set()).add(row.gene)
    return {k: tuple(sorted(v)) for k, v in out.items()}


def normalize_exclude_genes(exclude_genes):
    """Return ``{(partition or None, perturbation): tuple(genes)}`` from any accepted form.

    Accepted: a path to the TSV above; a mapping ``{perturbation: genes}`` (every partition);
    a mapping ``{(partition, perturbation): genes}`` (one partition; ``None`` = every
    partition). ``genes`` may be one name or an iterable of names.
    """
    if isinstance(exclude_genes, (str, os.PathLike)):
        return read_exclude_genes_tsv(exclude_genes)
    if not hasattr(exclude_genes, "items"):
        raise TypeError("exclude_genes must be a path to a TSV or a mapping "
                        "{perturbation: genes} / {(partition, perturbation): genes}")
    out = {}
    for key, genes in exclude_genes.items():
        if isinstance(key, tuple):
            if len(key) != 2:
                raise ValueError(f"exclude_genes key {key!r}: expected (partition, perturbation)")
            part, pert = key
            part = None if part is None else str(part)
        else:
            part, pert = None, key
        gl = [genes] if isinstance(genes, str) else list(genes)
        if not gl or any(str(g) == "" for g in gl):
            raise ValueError(f"exclude_genes[{key!r}]: empty gene list or empty gene name")
        out.setdefault((part, str(pert)), set()).update(str(g) for g in gl)
    if not out:
        raise ValueError("exclude_genes is empty")
    return {k: tuple(sorted(v)) for k, v in out.items()}


def listed_genes(exclusions):
    """Every gene named anywhere in a normalized exclusion map."""
    return {g for genes in exclusions.values() for g in genes}


def add_listed_genes(blocked, group_names, ctrl_group, gene_names, exclusions, partition_level):
    """Union the listed genes into a per-group block mask for one partition level.

    Parameters
    ----------
    blocked : dict[int, ndarray] or None
        The mask built so far (the target-gene mask, or None). Not modified.
    group_names : sequence of str
        The level's group labels, index = group code (control included).
    ctrl_group : int
        Index of the control group; never blocked.
    gene_names : sequence of str
        ``var_names`` in column order.
    exclusions : dict
        Output of :func:`normalize_exclude_genes`.
    partition_level : str
        The partition level being run; rows restricted to another level are skipped.

    Returns
    -------
    (blocked, report) -- the new mask (None when nothing is blocked at all, exactly like an
    empty target-gene mask) and a dict of counts for the log.
    """
    level = str(partition_level)
    gpos = {str(g): i for i, g in enumerate(gene_names)}
    out = dict(blocked) if blocked else {}
    present = {str(g) for k, g in enumerate(group_names) if k != ctrl_group}
    n_listed = n_pert_blocked = n_new = 0
    unknown = set()
    for k, g in enumerate(group_names):
        if k == ctrl_group:
            continue
        g = str(g)
        genes = set(exclusions.get((None, g), ())) | set(exclusions.get((level, g), ()))
        if not genes:
            continue
        n_listed += 1
        idx = sorted(gpos[x] for x in genes if x in gpos)
        unknown.update(x for x in genes if x not in gpos)
        if not idx:
            continue
        idx = np.asarray(idx, dtype=np.int64)
        prev = out.get(k)
        merged = idx if prev is None else np.union1d(prev, idx)
        added = len(merged) - (0 if prev is None else len(prev))
        if added:
            n_pert_blocked += 1
            n_new += added
            out[k] = merged
    absent = sorted(p for (part, p) in exclusions
                    if (part is None or part == level) and p not in present)
    report = {"partition": level,
              "listed_perturbations_present": n_listed,
              "listed_perturbations_absent": len(absent),
              "perturbations_with_extra_block": n_pert_blocked,
              "extra_genes_blocked": n_new,
              "listed_genes_not_in_var_names": len(unknown),
              "examples_absent": absent[:5],
              "examples_unknown_genes": sorted(unknown)[:5]}
    return (out if out else blocked), report
