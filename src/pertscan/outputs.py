"""Write the significance-test outputs (the schema is described in the README, "Outputs")."""
from __future__ import annotations

import os

#: columns a pertscan output frame always has, whatever it was partitioned by
FIXED_COLUMNS = frozenset({
    "n_cells", "perturbation", "rep", "l2", "n_pert_cells",
    "z_l2", "z_no_s0_l2", "null_mean_l2", "null_std_l2", "qval_l2_sam",
})


def detect_partition_column(df):
    """Return the name of the partition column in a pertscan output frame.

    Outputs carry the partition column under its own name, but some files call it
    ``cell_type`` whatever it held. A reader that must handle both cannot hard-code the name.
    Everything else in the schema is fixed, so the partition column is simply the remaining
    one.

    Raises if it is ambiguous rather than guessing.
    """
    # `l2` covers the top-N sweep's `l2_m<n>` replicate columns in a master_df. The sweep's
    # sam_fdr_df columns all start with z_, null_ or qval_, which the other prefixes cover.
    extra = [c for c in df.columns if c not in FIXED_COLUMNS
             and not c.startswith(("z_", "null_", "qval_", "l2"))]
    if len(extra) != 1:
        raise ValueError(
            f"cannot identify the partition column: expected exactly one non-standard "
            f"column, found {extra}. Pass the name explicitly.")
    return extra[0]


def write_master_df(master_df, stats_dir, file_prefix=""):
    """Persist the long-form replicate table: the partition column, ``perturbation``, one
    column per metric (``l2``, or ``l2_m<n>`` in a sweep), ``rep`` and ``n_cells``.

    This is the table ``compute_sam_fdr`` consumes: ``rep == 1`` is the observed value and
    ``rep != 1`` are the permutation nulls. Keeping it makes FDR calibration analyses
    possible without re-running the permutations. One example is a rotation construction,
    which promotes each null replicate to "observed" in turn and re-scores it against the
    remaining nulls, giving one complete-null screen per replicate.

    Written as ``[<prefix>_]master_df.parquet`` when a parquet engine is available (~3x
    smaller and far faster to read back), else as ``[<prefix>_]master_df.tsv.gz``. Returns
    the path written.
    """
    os.makedirs(stats_dir, exist_ok=True)
    pref = f"{file_prefix}_" if file_prefix else ""
    try:
        path = os.path.join(stats_dir, f"{pref}master_df.parquet")
        master_df.to_parquet(path, index=False)
    except Exception:                       # no pyarrow/fastparquet -> portable fallback
        path = os.path.join(stats_dir, f"{pref}master_df.tsv.gz")
        master_df.to_csv(path, sep="\t", index=False, compression="gzip")
    return path


def write_sam_outputs(sam_fdr_df, cell_counts_df, stats_dir, significance_dir,
                      file_prefix="", partition_column="cell_type"):
    """Write ``sam_fdr_df.tsv``, ``cell_counts.tsv`` and per-level ``pval_df_<level>.tsv``.

    - ``<stats_dir>/[<prefix>_]sam_fdr_df.tsv``  (n_cells, <partition_column>,
      perturbation, then the z / null-moment / qval columns of every metric)
    - ``<stats_dir>/[<prefix>_]cell_counts.tsv``  (<partition_column>, perturbation,
      n_pert_cells)
    - ``<significance_dir>/pval_df_<level>.tsv``  (n_cells, <partition_column>,
      perturbation, qval_l2_sam); filename spaces/slashes -> underscores, the column value
      kept verbatim. A sweep writes one ``pval_df_<level>__<metric>.tsv`` per metric.

    ``n_cells`` holds the constant ``"full_data"`` in every row; it is part of the schema,
    not a cell count. The partition column carries **its own name** in every output. It is
    ``cell_type`` only when that is what you partitioned by. Readers that must also accept
    files that call it ``cell_type`` should use :func:`pertscan.detect_partition_column`.
    """
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(significance_dir, exist_ok=True)
    pref = f"{file_prefix}_" if file_prefix else ""
    written = []

    sam_out = sam_fdr_df.copy()
    if "n_cells" not in sam_out.columns:
        sam_out.insert(0, "n_cells", "full_data")
    sam_path = os.path.join(stats_dir, f"{pref}sam_fdr_df.tsv")
    sam_out.to_csv(sam_path, sep="\t", index=False)
    written.append(sam_path)

    cc_path = os.path.join(stats_dir, f"{pref}cell_counts.tsv")
    cell_counts_df.to_csv(cc_path, sep="\t", index=False)
    written.append(cc_path)

    # One significance file per level per metric. A single-metric run writes
    # `pval_df_<level>.tsv`; a top-N sweep writes `pval_df_<level>__<metric>.tsv` per N.
    qcols = [c for c in sam_fdr_df.columns
             if c.startswith("qval_") and c.endswith("_sam")]
    if qcols and not sam_fdr_df.empty:
        for qcol in qcols:
            metric = qcol[len("qval_"):-len("_sam")]
            suffix = "" if metric == "l2" else f"__{metric}"
            proj = sam_fdr_df[["n_cells", partition_column, "perturbation", qcol]]
            for ct_name, grp in proj.groupby(partition_column):
                safe = str(ct_name).replace(" ", "_").replace("/", "_")
                p = os.path.join(significance_dir, f"pval_df_{safe}{suffix}.tsv")
                grp.to_csv(p, sep="\t", index=False)
                written.append(p)

    return written
