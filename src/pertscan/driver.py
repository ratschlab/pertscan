"""In-process Monte-Carlo permutation driver.

Runs every replicate of the test in one process, in parallel, with the data in memory.
For the L2 metric each replicate needs only per-(partition level, perturbation) group
means/std/counts, so a rep is two sparse-one-hot matmuls + top-N gene selection + an L2
on the selected-gene means. No per-cell distance is computed. Reps run in parallel per
partition level, and joblib memmaps the (read-only) level's matrix so workers share it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed

from .distances import l2_centroid_on_means, l2_prefix_curve
from .features import de_top_n_genes, de_top_n_genes_sorted
from .io import extract_normalized_counts
from .permute import shuffle_pert_labels_within_ct
from .stats import compute_sam_fdr, grouped_mean_std_fast, grouped_mean_std_streaming

N_CELLS_LABEL = "full_data"


def _as_top_n_list(top_n_features):
    """Return ``(list_of_n, is_sweep)`` for a scalar or sequence ``top_n_features``.

    A sequence -- even of length one -- selects the sweep path, which emits one ``l2_m<n>``
    column per N. A scalar selects the single-metric ``l2`` path.
    """
    if isinstance(top_n_features, (int, np.integer)):
        return [int(top_n_features)], False
    ns = sorted({int(n) for n in top_n_features})
    if not ns:
        raise ValueError("top_n_features sequence is empty")
    if any(n < 1 for n in ns):
        raise ValueError(f"top_n_features must be >= 1, got {ns}")
    return ns, True


def _as_s0_list(gene_s0_percentile):
    """Return ``(list_of_s0, is_sweep)`` for a scalar or sequence ``gene_s0_percentile``.

    Mirrors :func:`_as_top_n_list`. A sequence selects the sweep path, which prefixes every
    emitted metric with ``s<p>``; a scalar keeps the unprefixed names.

    NOTE the cost is NOT the same as the N-sweep. The selection score is N-independent, so one
    sort serves every N. It is NOT s0-independent (``d = logfc / (se + s0)``), so each s0
    needs its own score, sort and prefix curve. Only the group moments are shared. Expect a
    small multiple, not the N-sweep's ~1%.
    """
    if isinstance(gene_s0_percentile, (int, float, np.integer, np.floating)) \
            or gene_s0_percentile is None:
        return [gene_s0_percentile], False
    ps = sorted({float(p) for p in gene_s0_percentile})
    if not ps:
        raise ValueError("gene_s0_percentile sequence is empty")
    if any(p < 0 or p > 100 for p in ps):
        raise ValueError(f"gene_s0_percentile must be in [0, 100], got {ps}")
    return ps, True


def _metric_name(s0, n, s0_sweep):
    """``l2_m50`` for a single s0, ``l2_s5_m50`` when s0 is swept."""
    stem = "l2" if not s0_sweep else f"l2_s{s0:g}".replace(".", "p")
    return f"{stem}_m{n}"


@dataclass
class PermTestResult:
    """Everything one permutation run produced.

    ``sam_fdr_df`` is the headline table -- z, null moments and ``qval_<metric>_sam`` per
    (partition level, perturbation). ``master_df`` holds the underlying per-replicate
    distances and is what makes a later FDR re-calibration possible without re-running the
    permutations; ``write(..., write_master=True)`` persists it. ``cell_counts_df`` records
    how many cells each perturbation contributed, ``s0_values`` the s0 chosen per
    (n_cells, partition level, metric), and ``params`` the settings of the run. Every table
    carries the partition column under its own name, ``partition_column``.
    """
    sam_fdr_df: pd.DataFrame
    cell_counts_df: pd.DataFrame
    #: the obs column the analysis was split by; also the name of the column carrying it
    #: in every output frame
    partition_column: str = "cell_type"
    s0_values: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    #: long-form (<partition column>, perturbation, <metric columns>, rep, n_cells) table that
    #: produced ``sam_fdr_df``; ``rep == 1`` is the observed labelling
    master_df: pd.DataFrame = None

    def write(self, stats_dir, significance_dir, file_prefix="", write_master=False):
        """Write the standard outputs; with ``write_master`` also persist ``master_df``."""
        from .outputs import write_sam_outputs, write_master_df
        written = write_sam_outputs(
            self.sam_fdr_df, self.cell_counts_df, stats_dir, significance_dir,
            file_prefix=file_prefix, partition_column=self.partition_column,
        )
        if write_master and self.master_df is not None:
            written.append(write_master_df(self.master_df, stats_dir,
                                           file_prefix=file_prefix))
        return written


def _one_rep(X_ct, X2_ct, pert_codes_ct, n_groups, ctrl_group, group_names, ct_name,
             seed, top_n, gene_s0_percentile, control_in_shuffle, signed,
             low_memory=False, block_size=8192, strata_ct=None, partition_col="cell_type",
             blocked=None):
    """One replicate for one partition level -> list of
    {<partition column>, perturbation, <metric>, rep, n_cells}. ``seed`` is the replicate
    index: replicate 1 is the observed labelling, every other one is permuted with ``seed``."""
    codes = (pert_codes_ct if seed == 1
             else shuffle_pert_labels_within_ct(pert_codes_ct, seed, ctrl_group,
                                                control_in_shuffle, strata=strata_ct))
    if low_memory:
        mean, std, counts = grouped_mean_std_streaming(X_ct, codes, n_groups, block_size)
    else:
        mean, std, counts = grouped_mean_std_fast(X_ct, X2_ct, codes, n_groups)
    if counts[ctrl_group] < 2:
        return []

    top_ns, sweep = _as_top_n_list(top_n)
    s0s, s0_sweep = _as_s0_list(gene_s0_percentile)
    rows = []
    if sweep or s0_sweep:
        # One score-sorted selection at the largest N serves every smaller N as a prefix. The
        # group moments above dominate the replicate cost and are N-independent, so the extra
        # N values add only a sort + a cumsum, ~1% rather than ~Nx. s0 is different. It
        # enters the score, so each value needs its own sort and curve, but the moments (the
        # matmuls) are still computed once for all of them.
        acc = {}
        for s0 in s0s:
            top = de_top_n_genes_sorted(mean, std, counts, ctrl_group, top_ns[-1],
                                        s0, signed=signed, blocked=blocked)
            for k, idx in top.items():
                if counts[k] < 1:
                    continue
                row = acc.setdefault(k, {partition_col: ct_name,
                                         "perturbation": group_names[k],
                                         "rep": seed, "n_cells": N_CELLS_LABEL})
                for n, dist in l2_prefix_curve(mean, ctrl_group, k, idx, top_ns).items():
                    row[_metric_name(s0, n, s0_sweep)] = dist
        return list(acc.values())

    top = de_top_n_genes(mean, std, counts, ctrl_group, top_ns[0], s0s[0],
                         signed=signed, blocked=blocked)
    for k, idx in top.items():
        if counts[k] < 1:
            continue
        rows.append({
            partition_col: ct_name,
            "perturbation": group_names[k],
            "l2": l2_centroid_on_means(mean, ctrl_group, k, idx),
            "rep": seed,
            "n_cells": N_CELLS_LABEL,
        })
    return rows


def run_permutation_test(
    adata,
    *,
    partition_column=None,
    cell_type_column=None,
    perturbation_column,
    control_condition,
    cell_types=None,
    perturbations=None,
    top_n_features=100,
    gene_s0_percentile=5,
    s0_percentile=5,
    n_reps=1000,
    n_jobs=-1,
    control_in_shuffle=True,
    signed_selection=False,
    min_cells_per_perturbation=40,
    min_cells_per_pert_per_ct=40,
    already_normalized=False,
    backend="loky",
    low_memory=False,
    block_size=8192,
    strata_column=None,
    exclude_target_gene=False,
    exclude_genes=None,
    verbose=True,
):
    """Run the distance/permutation significance test on an AnnData or h5ad path.

    Parameters
    ----------
    adata : AnnData, str or PathLike
        The data, or the path of an ``.h5ad`` file. ``.obs`` holds the partition and
        perturbation columns; ``.X`` holds raw counts or log-normalised expression (see
        ``already_normalized``).
    partition_column : str
        The column the analysis is **split by**. Each of its levels is tested separately,
        with its own permutation null, its own ``s0``, its own pooled reference and its own
        q-values, and a perturbation is only ever compared with controls at the same level.
        Cell type is the usual choice, but nothing here is specific to cell types. Tissue,
        timepoint or donor work identically.

        Distinguish it from ``strata_column``, which does *not* create separate tests:

        - **partition** a variable when you want separate q-values per level, because an
          effect can be present at one level and absent at another and you want to report
          both;
        - **stratify** a variable when you want its effect removed from the comparison but
          do *not* want separate q-values for it.

        Both restrict the permutation, so the effective stratum is
        ``partition_column`` x ``strata_column``.

        Every output carries the partition column under its own name; see
        :func:`pertscan.detect_partition_column`.
    cell_type_column : str
        Another name for ``partition_column``. Give exactly one of the two.
    perturbation_column : str
        ``.obs`` column with each cell's perturbation label. Cells labelled ``NaN``, ``nan``,
        ``None``, ``unassigned`` or ``multiple``, or with a ``+`` in the label, are dropped.
    control_condition : str
        The control label, a value of ``perturbation_column``.
    cell_types : sequence of str, "all" or None
        Partition levels to test. None or "all" (default) tests every level.
    top_n_features : int or sequence of int
        Genes kept per perturbation for the L2 selection.

        An **int** (default 100) runs the single-metric path and emits an ``l2`` column in
        ``master_df`` plus ``z_l2`` / ``qval_l2_sam`` in ``sam_fdr_df``.

        A **sequence** runs a sweep. Every N is evaluated inside the *same* replicate, from
        one score-sorted selection, and each emits its own metric named ``l2_m<n>``
        (``z_l2_m<n>``, ``qval_l2_m<n>_sam``, ...). This is far cheaper than one run per N.
        A replicate is dominated by the two group-moment matmuls, which do not depend on N,
        so the extra N values cost only a sort and a cumulative sum. The sweep is also
        *paired*. Every N sees the identical permutation draw, so differences between N
        values carry no permutation noise.

        Values are sorted and de-duplicated. A one-element sequence still selects the sweep
        path (and so the ``l2_m<n>`` naming); pass a bare int for the single-metric names.
    perturbations : sequence of str or None
        Test only these perturbations; the control is always kept. None (default) tests all.
        The other perturbations' cells are dropped before anything is computed, so they leave
        the permutation pool and the FDR as well: the q-values differ from those of a full
        run. To report a subset of a full run, filter its output instead.
    gene_s0_percentile : float, sequence of float, or None
        SAM s0 of the gene-selection statistic ``d = logFC / (SE + s0)``, as a percentile of
        the per-gene SE (default 5). None sets s0 to 0, so genes are ranked by the
        unmoderated Welch t. A sequence runs an s0 sweep crossed with the top-N values. Every
        metric is then named ``l2_s<p>_m<n>``, with a decimal point in p written as ``p``.
    s0_percentile : float
        SAM s0 of the distance z-score, as a percentile of the null standard deviations of
        the partition level's perturbations (default 5).
    n_reps : int
        Replicates per partition level, the observed one included (default 1000). Replicate
        1 is the observed labelling and replicates 2..n_reps are permutations, so 1000 is
        1 observed + 999 permutations. Replicate r is permuted with
        ``numpy.random.default_rng(r)``, so the same ``n_reps`` and numpy version give the
        same permutations.
    n_jobs : int
        Parallel workers over replicates (joblib; default -1, all CPUs). Does not change the
        result.
    control_in_shuffle : bool
        If True (default), control and perturbed cells form one exchangeable pool under
        permutation. If False, control cells keep their label and only the non-control
        labels are shuffled among the non-control cells.
    signed_selection : bool
        If True, rank candidate genes by signed d instead of |d|, so a perturbation's features
        come from one direction only (default False).
    min_cells_per_perturbation : int
        Test only perturbations with at least this many cells over all tested partition
        levels (default 40). The control is exempt.
    min_cells_per_pert_per_ct : int
        Test a perturbation in a partition level only if it has at least this many cells
        there (default 40). The control is exempt.
    already_normalized : bool
        If True, use ``.X`` as is (log-normalised expression). If False (default), ``.X`` is
        read as raw counts and normalised with ``normalize_total(target_sum=1e4)`` and
        ``log1p``; a warning is issued when its maximum is below 15.
    backend : str
        joblib backend for the replicates (default "loky"). ``low_memory`` replaces "loky"
        with "threading".
    low_memory : bool
        If True, keep ``X`` sparse, never materialize ``X2`` (stream it in
        ``block_size``-row chunks), and run reps on a **threading** backend so the one
        matrix is shared, not copied. Peak memory drops from ~``2 * dense(X)`` to
        ~``sparse(X) + a block``, which lets a big or high-density partition level run on a
        laptop. Slower per rep than the default. Pair it with a modest ``n_jobs``, because
        each thread holds its own block temporaries. With a path, the file is read in backed
        mode and only the cells that pass the filters are loaded, which requires
        ``already_normalized=True``.
    block_size : int
        Rows per streamed block in ``low_memory`` mode (smaller = lower peak, more Python
        overhead).
    strata_column : str, sequence of str, or None
        An ``obs`` column (animal, library, batch ...) to permute *within*. Several columns
        block on the combination of their levels. The default (None) shuffles labels freely
        inside a partition level, which assumes a perturbation's cells behave like a random
        sample of that level's cells. Set this when they do not. A restricted permutation
        gives every null group the observed group's exact per-stratum composition, so the
        covariate cancels from both arms.

        It is not free and not always possible. A perturbation whose strata contain no
        other cells becomes immovable, and restricting shrinks the permutation space, so a
        saturated null yields a falsely precise q. Run
        :func:`pertscan.diagnostics.assess_strata` first. It reports whether the labels
        are confounded at all, which perturbations become immovable, and how much space
        survives. Choosing the strata and interpreting the result are up to you. The test
        runs either way.
    exclude_target_gene : bool
        If True, remove each perturbation's own target gene, the ``var_name`` equal to its
        label, from its candidate features. This applies to the observed and to every
        permuted replicate, so the null is built from the same statistic. A label that names
        no gene (a non-targeting control, a guide-level label) blocks nothing. Default False.
    exclude_genes : path, mapping or None
        Genes to take out of contention for SPECIFIC perturbations, beyond and combinable
        with ``exclude_target_gene``. Either a TSV with columns ``perturbation`` and ``gene``
        (optionally ``partition``), or a mapping ``{perturbation: genes}`` or
        ``{(partition, perturbation): genes}``. Each listed gene is removed from the listed
        perturbation's candidate features only, in every replicate, permuted ones included.
        This is the same mechanism as the target-gene mask. A typical use is a cis
        off-target, a gene next to a CRISPRi target that the guide also silences. Matching is
        by exact name. Listed perturbations or genes that are absent are reported, not fatal.
        A list none of whose genes is a ``var_name`` raises, because it is almost certainly in
        the wrong namespace. See :mod:`pertscan.exclusions`. None (default) leaves the run
        unchanged.
    verbose : bool
        Print progress (default True).

    Returns
    -------
    PermTestResult
        ``.sam_fdr_df``, ``.cell_counts_df``, ``.master_df`` and ``.write(...)``.
    """
    from .config import resolve_partition_column
    cell_type_column = resolve_partition_column(partition_column, cell_type_column)

    # Parsed before the (possibly long) data load, so a malformed list fails fast.
    exclusions = None
    if exclude_genes is not None:
        from .exclusions import normalize_exclude_genes
        exclusions = normalize_exclude_genes(exclude_genes)

    # low_memory defers to io's backed reader (keeps the path); otherwise load fully now.
    if isinstance(adata, (str, os.PathLike)) and not low_memory:
        import anndata as ad
        if verbose:
            print(f"[pertscan] reading {adata}", flush=True)
        adata = ad.read_h5ad(adata)

    X, gene_names, ct, pert, strata = extract_normalized_counts(
        adata, cell_type_column, perturbation_column, control_condition,
        cell_types_of_interest=cell_types, perturbations=perturbations,
        min_cells_per_perturbation=min_cells_per_perturbation,
        min_cells_per_pert_per_ct=min_cells_per_pert_per_ct,
        already_normalized=already_normalized, keep_sparse=low_memory,
        strata_column=strata_column, verbose=verbose,
    )
    ctrl = str(control_condition)
    if exclusions is not None:
        from .exclusions import listed_genes
        wanted = listed_genes(exclusions)
        if not wanted & {str(g) for g in gene_names}:
            raise ValueError(
                f"exclude_genes: none of its {len(wanted)} genes is a var_name (e.g. "
                f"{sorted(wanted)[:3]} vs {list(gene_names[:3])}) -- wrong gene namespace?")

    # low_memory shares one sparse matrix across threads; loky would pickle a full copy
    # per worker (OOM on the large matrices this mode exists for), so force threading.
    eff_backend = backend
    if low_memory and backend == "loky":
        eff_backend = "threading"

    # ---- per-CT group bookkeeping (cheap; big matrices built per CT below) ----
    ct_blocks = []          # (ct_name, cell_idx, codes, group_names, ctrl_group, n_groups)
    cell_counts_rows = []
    for ct_name in sorted(set(ct)):
        cell_idx = np.where(ct == ct_name)[0]
        group_names, codes = np.unique(pert[cell_idx], return_inverse=True)  # sorted unique
        if ctrl not in group_names:
            if verbose:
                print(f"[pertscan] '{ct_name}': no control cells -> skip", flush=True)
            continue
        n_groups = len(group_names)
        if n_groups < 2:
            if verbose:
                print(f"[pertscan] '{ct_name}': no non-control perturbations -> skip", flush=True)
            continue
        ctrl_group = int(np.where(group_names == ctrl)[0][0])
        counts = np.bincount(codes, minlength=n_groups)
        ct_blocks.append((ct_name, cell_idx, codes.astype(np.int32),
                          list(group_names), ctrl_group, n_groups,
                          None if strata is None else strata[cell_idx]))
        for k in range(n_groups):
            if k != ctrl_group:
                cell_counts_rows.append({cell_type_column: ct_name,
                                         "perturbation": group_names[k],
                                         "n_pert_cells": int(counts[k])})

    if not ct_blocks:
        raise ValueError("No cell type had control cells and >=1 non-control "
                         "perturbation after filtering.")

    # ---- run replicates, one cell type at a time (bounds peak memory) ----
    all_rows = []
    excl_reports = []
    for ct_name, cell_idx, codes, group_names, ctrl_group, n_groups, strata_ct in ct_blocks:
        if low_memory:
            # avoid a full second copy when the CT is the whole matrix (single-CT run)
            X_ct = X if len(cell_idx) == X.shape[0] else X[cell_idx]
            X_ct = X_ct.tocsr() if (sp.issparse(X_ct) and not sp.isspmatrix_csr(X_ct)) else X_ct
            X2_ct = None                             # streamed per block, never held
        else:
            # Widen to float64 ONCE, outside the replicate loop. The one-hot G in
            # grouped_mean_std_fast is float64, so scipy upcasts a float32 operand on every
            # matmul. Each upcast allocates a full float64 copy of the matrix, for both
            # matmuls of a replicate and in every worker at once. One such copy of a
            # 359k x 11,727 partition level takes 33.6 GB. This allocation, not the
            # arithmetic, dominates the cost of a replicate. Widening once removes the
            # temporaries and makes a replicate about 4x faster on a matrix of that size.
            #
            # Values are UNCHANGED. float32 -> float64 is exact, and X2 is still squared in
            # float32 before widening, so both matmul operands hold bit-for-bit what the
            # upcast would have produced.
            X_ct32 = np.ascontiguousarray(X[cell_idx])
            X2_ct = (X_ct32 * X_ct32).astype(np.float64)
            X_ct = X_ct32.astype(np.float64)
            del X_ct32
        if verbose:
            print(f"[pertscan] {ct_name}: {n_groups - 1} perts, {X_ct.shape[0]} cells, "
                  f"{n_reps} reps{' (low-memory/streaming)' if low_memory else ''} ...",
                  flush=True)
        # Optionally take each perturbation's OWN target gene out of contention. Matching is by
        # exact name between the perturbation label and a var_name; a label that names no gene
        # (a non-targeting control, a multi-gene label) simply blocks nothing. The mask is keyed
        # by GROUP INDEX and passed to every replicate, permuted ones included, so the null is
        # built from the same statistic as the observation.
        blocked = None
        if exclude_target_gene:
            gpos = {g: i for i, g in enumerate(gene_names)}
            blocked = {k: np.array([gpos[str(g)]])
                       for k, g in enumerate(group_names)
                       if k != ctrl_group and str(g) in gpos}
            if verbose:
                print(f"[pertscan] {ct_name}: blocking own target gene for "
                      f"{len(blocked)}/{n_groups - 1} perturbations", flush=True)
        # Optionally take LISTED genes out of contention for LISTED perturbations (exclude_genes),
        # unioned with the target-gene mask; same keying, same use in every replicate.
        if exclusions is not None:
            from .exclusions import add_listed_genes
            blocked, rep = add_listed_genes(blocked, group_names, ctrl_group, gene_names,
                                            exclusions, ct_name)
            excl_reports.append(rep)
            if verbose:
                print(f"[pertscan] {ct_name}: exclude_genes -- {rep['extra_genes_blocked']} "
                      f"extra gene(s) blocked for {rep['perturbations_with_extra_block']} "
                      f"perturbation(s); {rep['listed_perturbations_present']} listed "
                      f"perturbation(s) present, {rep['listed_perturbations_absent']} absent "
                      f"{rep['examples_absent']}; {rep['listed_genes_not_in_var_names']} listed "
                      f"gene(s) not in var_names {rep['examples_unknown_genes']}", flush=True)
        rep_rows = Parallel(n_jobs=n_jobs, backend=eff_backend,
                            verbose=(10 if verbose else 0))(
            delayed(_one_rep)(X_ct, X2_ct, codes, n_groups, ctrl_group, group_names,
                              ct_name, seed, top_n_features, gene_s0_percentile,
                              control_in_shuffle, signed_selection,
                              low_memory, block_size, strata_ct, cell_type_column, blocked)
            for seed in range(1, n_reps + 1)
        )
        for rows in rep_rows:
            all_rows.extend(rows)
        del X_ct, X2_ct

    master_df = pd.DataFrame(all_rows)
    top_ns, sweep = _as_top_n_list(top_n_features)
    s0s, s0_sweep = _as_s0_list(gene_s0_percentile)
    metrics = (tuple(_metric_name(s0, n, s0_sweep) for s0 in s0s for n in top_ns)
               if (sweep or s0_sweep) else ("l2",))
    sam_fdr_df, s0_values = compute_sam_fdr(master_df, metrics=metrics,
                                            s0_percentile=s0_percentile,
                                            partition_col=cell_type_column)
    cell_counts_df = pd.DataFrame(cell_counts_rows)
    return PermTestResult(
        sam_fdr_df=sam_fdr_df, cell_counts_df=cell_counts_df, s0_values=s0_values,
        master_df=master_df, partition_column=cell_type_column,
        params=dict(top_n_features=top_n_features, gene_s0_percentile=gene_s0_percentile,
                    s0_percentile=s0_percentile, n_reps=n_reps,
                    control_in_shuffle=control_in_shuffle,
                    signed_selection=signed_selection, low_memory=low_memory,
                    strata_column=strata_column, exclude_target_gene=exclude_target_gene,
                    exclude_genes=(None if exclude_genes is None else
                                   str(exclude_genes) if isinstance(exclude_genes, (str, os.PathLike))
                                   else "mapping"),
                    exclude_genes_report=(excl_reports if exclusions is not None else None)),
    )
