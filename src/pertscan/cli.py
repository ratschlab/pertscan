"""Command-line interface: ``pertscan run``, ``diagnose``, ``init`` and ``simulate``."""
from __future__ import annotations

import argparse
import sys

#: What ``--gene-s0 none`` parses to. On ``run`` a flag left at None was not given, so turning
#: the gene-level s0 off needs a value of its own. cmd_run and cmd_init turn it into the None
#: that the driver takes, which ranks genes by the unmoderated Welch t.
GENE_S0_OFF = "none"

GENE_S0_HELP = ("SAM s0 of the gene-selection statistic, as a percentile of the per-gene SEs "
                "(default 5). 'none' sets it to 0, so genes are ranked by the unmoderated "
                "Welch t.")
TOP_N_HELP = ("genes per perturbation (default 100). Several values run a sweep in the same "
              "permutations, with one l2_m<n> metric each")
S0_HELP = ("SAM s0 of the distance z-score, as a percentile of the null SDs of the partition "
           "level's perturbations (default 5)")
N_REPS_HELP = ("replicates per partition level, the observed one included (default 1000, "
               "which is 1 observed + 999 permutations). Replicate r is permuted with seed r, "
               "so the same value gives the same permutations")
MIN_CELLS_HELP = ("test only perturbations with at least this many cells over all tested "
                  "partition levels (default 40; the control is exempt)")
MIN_CELLS_CT_HELP = ("test a perturbation in a partition level only if it has at least this many "
                     "cells there (default 40; the control is exempt)")
STATS_DIR_HELP = ("directory for sam_fdr_df.tsv and cell_counts.tsv "
                  "(default ./results/distance_stats)")
SIG_DIR_HELP = ("directory for the per-level significance files pval_df_<level>.tsv "
                "(default ./results/significance)")
PREFIX_HELP = "prefix for the files in the stats directory: <prefix>_sam_fdr_df.tsv (default none)"
PARTITION_HELP = ("column the analysis is SPLIT by. Each level gets its own null, s0 and "
                  "q-values. Cell type is the usual choice, not a requirement. Distinct from "
                  "--strata-column, which restricts the permutation without creating separate "
                  "tests. --cell-type-column is another name for it.")
PERT_COL_HELP = "obs column with each cell's perturbation label"
CONTROL_HELP = "the control label: a value of the perturbation column"


def _gene_s0(value):
    """argparse type for ``--gene-s0``: a percentile, or ``none`` for no gene-level s0."""
    if value.strip().lower() == GENE_S0_OFF:
        return GENE_S0_OFF
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a percentile or 'none', got {value!r}") from None


def _gene_s0_value(parsed, default):
    """The driver's ``gene_s0_percentile`` for a parsed ``--gene-s0``: ``default`` when the flag
    was not given, None for ``none``, otherwise the number."""
    if parsed is None:
        return default
    return None if parsed == GENE_S0_OFF else parsed


def _add_common_knobs(p):
    p.add_argument("--top-n", type=int, nargs="+", default=100, dest="top_n_features",
                   help=TOP_N_HELP)
    p.add_argument("--gene-s0", type=_gene_s0, default=5, dest="gene_s0_percentile",
                   help=GENE_S0_HELP)
    p.add_argument("--s0", type=float, default=5, dest="s0_percentile", help=S0_HELP)
    p.add_argument("--n-reps", type=int, default=1000, help=N_REPS_HELP)
    p.add_argument("--min-cells-per-pert", type=int, default=40, dest="min_cells_per_perturbation",
                   help=MIN_CELLS_HELP)
    p.add_argument("--min-cells-per-pert-per-ct", type=int, default=40, dest="min_cells_per_pert_per_ct",
                   help=MIN_CELLS_CT_HELP)
    p.add_argument("--stats-dir", default="./results/distance_stats", help=STATS_DIR_HELP)
    p.add_argument("--significance-dir", default="./results/significance", help=SIG_DIR_HELP)
    p.add_argument("--file-prefix", default="", help=PREFIX_HELP)
    p.add_argument("--already-normalized", action="store_true",
                   help="write already_normalized: true (use .X as is) instead of guessing it "
                        "from the data")


def cmd_run(args):
    from .config import PermTestConfig, load_config
    from .driver import run_permutation_test

    if args.config:
        cfg = load_config(args.config)

        # Flags given alongside --config override the file. Anything left at None was
        # not given. The four flags that DEFINE the dataset are refused, not applied.
        # Silently running the config's h5ad when the caller pointed at a different file
        # is the worst failure this tool can have. Overriding a column name would also
        # leave the config's cell_types list incoherent.
        conflicting = [n for n, v in (("--h5ad", args.h5ad),
                                      ("--partition-column/--cell-type-column", args.cell_type_column),
                                      ("--perturbation-column", args.perturbation_column),
                                      ("--control", args.control)) if v is not None]
        if conflicting:
            sys.exit(f"pertscan run: {', '.join(conflicting)} cannot be combined with "
                     f"--config -- these define the dataset. Edit {args.config} instead.")

        def _override(attr, value, label):
            if value is not None and getattr(cfg, attr) != value:
                print(f"[pertscan] --config override: {label} "
                      f"{getattr(cfg, attr)!r} -> {value!r}")
            if value is not None:
                setattr(cfg, attr, value)

        for attr, value, label in (
            ("cell_types", args.cell_types, "cell_types"),
            ("perturbations", args.perturbations, "perturbations"),
            ("top_n_features", args.top_n_features, "top_n_features"),
            ("gene_s0_percentile", args.gene_s0_percentile, "gene_s0_percentile"),
            ("s0_percentile", args.s0_percentile, "s0_percentile"),
            ("min_cells_per_perturbation", args.min_cells_per_perturbation, "min_cells_per_perturbation"),
            ("min_cells_per_pert_per_ct", args.min_cells_per_pert_per_ct, "min_cells_per_pert_per_ct"),
            ("already_normalized", args.already_normalized, "already_normalized"),
            ("exclude_target_gene", args.exclude_target_gene, "exclude_target_gene"),
            ("exclude_genes_tsv", args.exclude_genes_tsv, "exclude_genes_tsv"),
            ("control_in_shuffle", args.control_in_shuffle, "control_in_shuffle"),
            ("signed_selection", args.signed_selection, "signed_selection"),
        ):
            _override(attr, value, label)
        # `--gene-s0 none` was applied above under its CLI spelling. The driver's is None.
        if cfg.gene_s0_percentile == GENE_S0_OFF:
            cfg.gene_s0_percentile = None

        if args.n_jobs is not None:
            cfg.n_jobs = args.n_jobs
        if args.n_reps is not None:
            cfg.n_reps = args.n_reps
        if args.stats_dir is not None:
            cfg.stats_dir = args.stats_dir
        if args.significance_dir is not None:
            cfg.significance_dir = args.significance_dir
        if args.file_prefix is not None:
            cfg.file_prefix = args.file_prefix
        if args.low_memory is not None:
            cfg.low_memory = args.low_memory
        if args.block_size is not None:
            cfg.block_size = args.block_size
        if args.strata_column is not None:
            cfg.strata_column = args.strata_column
    else:
        if not (args.h5ad and args.cell_type_column and args.perturbation_column and args.control):
            sys.exit("pertscan run: provide --config, or --h5ad + --cell-type-column + "
                     "--perturbation-column + --control")
        cfg = PermTestConfig(
            h5ad=args.h5ad, cell_type_column=args.cell_type_column,
            perturbation_column=args.perturbation_column, control_condition=args.control,
            cell_types=(args.cell_types or "all"),
            perturbations=args.perturbations,
            already_normalized=bool(args.already_normalized),
            exclude_target_gene=bool(args.exclude_target_gene),
            exclude_genes_tsv=args.exclude_genes_tsv,
            control_in_shuffle=(args.control_in_shuffle
                                if args.control_in_shuffle is not None else True),
            signed_selection=bool(args.signed_selection),
            top_n_features=(args.top_n_features if args.top_n_features is not None else 100),
            gene_s0_percentile=_gene_s0_value(args.gene_s0_percentile, 5),
            s0_percentile=(args.s0_percentile if args.s0_percentile is not None else 5),
            min_cells_per_perturbation=(args.min_cells_per_perturbation
                                        if args.min_cells_per_perturbation is not None else 40),
            min_cells_per_pert_per_ct=(args.min_cells_per_pert_per_ct
                                       if args.min_cells_per_pert_per_ct is not None else 40),
            n_reps=(args.n_reps if args.n_reps is not None else 1000),
            n_jobs=(args.n_jobs if args.n_jobs is not None else -1),
            low_memory=bool(args.low_memory),
            block_size=(args.block_size if args.block_size is not None else 8192),
            strata_column=args.strata_column,
            stats_dir=(args.stats_dir or "./results/distance_stats"),
            significance_dir=(args.significance_dir or "./results/significance"),
            file_prefix=(args.file_prefix or ""),
        )

    res = run_permutation_test(
        cfg.h5ad, cell_type_column=cfg.cell_type_column,
        perturbation_column=cfg.perturbation_column, control_condition=cfg.control_condition,
        cell_types=cfg.cell_types, perturbations=cfg.perturbations,
        top_n_features=cfg.top_n_features,
        gene_s0_percentile=cfg.gene_s0_percentile, s0_percentile=cfg.s0_percentile,
        n_reps=cfg.n_reps, n_jobs=cfg.n_jobs, control_in_shuffle=cfg.control_in_shuffle,
        signed_selection=cfg.signed_selection,
        min_cells_per_perturbation=cfg.min_cells_per_perturbation,
        min_cells_per_pert_per_ct=cfg.min_cells_per_pert_per_ct,
        already_normalized=cfg.already_normalized,
        low_memory=cfg.low_memory, block_size=cfg.block_size,
        strata_column=cfg.strata_column,
        exclude_target_gene=cfg.exclude_target_gene,
        exclude_genes=cfg.exclude_genes_tsv,
    )
    written = res.write(cfg.stats_dir, cfg.significance_dir, file_prefix=cfg.file_prefix,
                        write_master=bool(args.write_master))
    qcols = [c for c in res.sam_fdr_df.columns
             if c.startswith("qval_") and c.endswith("_sam")]
    n_hits = int((res.sam_fdr_df[qcols[0]] < 0.05).sum()) if (qcols and len(res.sam_fdr_df)) else 0
    print(f"\n[pertscan] done: {len(res.sam_fdr_df)} (cell_type, perturbation) tested, "
          f"{n_hits} significant at q<0.05")
    for w in written:
        print(f"  wrote {w}")


def cmd_init(args):
    import anndata as ad
    import pandas as pd
    from .config import PermTestConfig
    from .io import INVALID_PERTS, looks_lognormalized

    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs = adata.obs
    for col in (args.cell_type_column, args.perturbation_column):
        if col not in obs.columns:
            sys.exit(f"pertscan init: column '{col}' not in obs (have: {list(obs.columns)[:12]})")
    pert = obs[args.perturbation_column].astype(str)
    if args.control not in set(pert):
        sys.exit(f"pertscan init: control '{args.control}' not a value of "
                 f"'{args.perturbation_column}'")

    ct_all = obs[args.cell_type_column].astype(str)
    cell_types = list(ct_all.unique()) if (args.cell_types in (None, ["all"], "all")) \
        else list(args.cell_types)

    # normalization auto-detect (unless user forced --already-normalized)
    already_norm = bool(args.already_normalized)
    if not already_norm:
        try:
            already_norm = looks_lognormalized(adata)
            print(f"[pertscan init] auto-detected already_normalized={already_norm} "
                  f"(set --already-normalized to override)")
        except Exception as e:  # noqa: BLE001
            print(f"[pertscan init] could not inspect .X ({e}); assuming already_normalized=False")

    # per-CT retained-perturbation counts under the two filters (obs only)
    valid = (pert.notna() & ~pert.isin(INVALID_PERTS)
             & ~pert.str.contains(r"\+", na=False))
    print("[pertscan init] retained non-control perturbations per cell type:")
    for ct in cell_types:
        m = valid & (ct_all == ct)
        vc = pert[m].value_counts()
        vc = vc[vc.index != args.control]
        kept = vc[(vc >= args.min_cells_per_perturbation) & (vc >= args.min_cells_per_pert_per_ct)]
        print(f"    {ct}: {len(kept)} perts (of {len(vc)}) pass min-cell filters")

    cfg = PermTestConfig(
        h5ad=args.h5ad, cell_type_column=args.cell_type_column,
        perturbation_column=args.perturbation_column, control_condition=args.control,
        cell_types=cell_types, already_normalized=already_norm,
        top_n_features=args.top_n_features,
        gene_s0_percentile=_gene_s0_value(args.gene_s0_percentile, 5),
        s0_percentile=args.s0_percentile, n_reps=args.n_reps,
        min_cells_per_perturbation=args.min_cells_per_perturbation,
        min_cells_per_pert_per_ct=args.min_cells_per_pert_per_ct,
        stats_dir=args.stats_dir, significance_dir=args.significance_dir,
        file_prefix=args.file_prefix,
    )
    cfg.save(args.out)
    print(f"\n[pertscan init] wrote {args.out}\n  run it with:  pertscan run --config {args.out}")


def cmd_diagnose(args):
    """Assess a covariate as a stratification variable, before committing to it."""
    from .diagnostics import assess_strata
    rep = assess_strata(
        args.h5ad, cell_type_column=args.cell_type_column,
        perturbation_column=args.perturbation_column, control_condition=args.control,
        strata_column=args.strata_column, cell_types=args.cell_types,
        min_cells_per_perturbation=args.min_cells_per_perturbation,
        n_perm=args.n_perm, n_reps=args.n_reps, seed=args.seed,
        min_control_per_stratum=args.min_control_per_stratum, verbose=True)
    # With several columns the report above describes their combination, which is the set of
    # blocks the permutation would be confined to. Each column is also assessed on its own,
    # because that tells you which one is doing the work and which is free.
    cols = args.strata_column if isinstance(args.strata_column, list) else [args.strata_column]
    if len(cols) > 1:
        print("\n=== each blocking column on its own ===", flush=True)
        for col in cols:
            sub = assess_strata(
                args.h5ad, cell_type_column=args.cell_type_column,
                perturbation_column=args.perturbation_column, control_condition=args.control,
                strata_column=col, cell_types=args.cell_types,
                min_cells_per_perturbation=args.min_cells_per_perturbation,
                n_perm=args.n_perm, n_reps=args.n_reps, seed=args.seed,
                min_control_per_stratum=args.min_control_per_stratum, verbose=False)
            print("\n" + sub.summary(), flush=True)

    if args.out_prefix:
        pp, ps = f"{args.out_prefix}_per_perturbation.tsv", f"{args.out_prefix}_per_stratum.tsv"
        rep.per_perturbation.to_csv(pp, sep="\t", index=False)
        rep.per_stratum.to_csv(ps, sep="\t", index=False)
        print(f"\n[pertscan] wrote {pp} and {ps}", flush=True)



def cmd_simulate(args):
    """Plant synthetic perturbations with exact ground truth on a real control pool."""
    import numpy as np
    import pandas as pd

    from .simulate import cross_probes, load_control_pool, read_probes_tsv, simulate
    from .simulate.validate import validate_simulation

    if args.probes_tsv and (args.lambdas or args.n_affected_genes):
        sys.exit("pertscan simulate: --probes-tsv is mutually exclusive with the grid flags "
                 "(--lambdas / --n-affected-genes)")
    pool = load_control_pool(args.control_h5ad, verbose=args.verbose)
    probes = (read_probes_tsv(args.probes_tsv) if args.probes_tsv else
              cross_probes(log2fc=args.lambdas or [1.0],
                           n_affected_genes=args.n_affected_genes or [200],
                           n_cells=args.probe_sizes))
    if args.empirical_sizes:
        col = pd.read_csv(args.empirical_sizes, sep="\t")
        emp = (col["n_cells"] if "n_cells" in col.columns else col.iloc[:, -1]).to_numpy()
        emp = emp[emp >= args.min_null_size]
        if not emp.size:
            sys.exit(f"pertscan simulate: no arm sizes in {args.empirical_sizes} reach "
                     f"--min-null-size {args.min_null_size}")
    else:
        emp = np.array([], dtype=int)

    screen = simulate(
        pool, probes, master_seed=args.seed, n_control=args.n_control,
        null_probe_sizes=[n for n in args.probe_sizes for _ in range(args.null_probe_reps)],
        filler_sizes=emp, penetrance=args.penetrance, n_strata=args.n_strata,
        min_detection=args.min_detection, max_library_loss=args.max_library_loss,
        target_library_loss=args.target_library_loss,
        max_planted_fraction=args.max_planted_fraction, matched_null=args.matched_null,
        perturbation_column=args.perturbation_column, control_name=args.control_name,
        partition_column=args.partition_column, partition_value=args.partition_value,
        verbose=args.verbose)
    for f in screen.write(args.out, write_h5ad=args.write_h5ad):
        print(f"[pertscan simulate] wrote {f}", flush=True)
    if args.validate:
        rep = validate_simulation(screen, verbose=args.verbose)
        import json, os
        with open(os.path.join(args.out, "gate_a.json"), "w") as fh:
            json.dump(rep.checks, fh, indent=2, default=str)
        rep.per_perturbation.to_csv(os.path.join(args.out, "gate_a_per_perturbation.tsv"),
                                    sep="\t", index=False)
        if not rep.ok:
            sys.exit(f"pertscan simulate: construction gates FAILED: {rep.failed}")
        print("[pertscan simulate] all construction gates passed", flush=True)

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="pertscan",
        description="Which perturbations change the transcriptome: an L2 distance on each "
                    "perturbation's top-N genes, against a label-permutation null with "
                    "SAM-style q-values.")
    sub = ap.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run the permutation test (from a config or flags)")
    r.add_argument("--config", default=None,
                   help="path to a pertscan YAML config (pertscan init writes one); flags "
                        "given with it override the file")
    r.add_argument("--h5ad", default=None,
                   help="input .h5ad (with --config, set data.h5ad in the file instead)")
    r.add_argument("--partition-column", "--cell-type-column", default=None,
                   dest="cell_type_column", help=PARTITION_HELP)
    r.add_argument("--perturbation-column", default=None, help=PERT_COL_HELP)
    r.add_argument("--control", default=None, help=CONTROL_HELP)
    r.add_argument("--cell-types", nargs="+", default=None,
                   help="partition levels to test (default: all)")
    r.add_argument("--perturbations", nargs="+", default=None, metavar="P",
                   help="test only these perturbations (default: all). The control is always "
                        "kept. The other perturbations' cells are dropped before the test, so "
                        "the q-values differ from a full run's. This restricts the test rather "
                        "than filtering a report.")
    r.add_argument("--n-jobs", type=int, default=None,
                   help="parallel workers over replicates (default -1, all CPUs). Does not "
                        "change the result")
    r.add_argument("--n-reps", type=int, default=None, help=N_REPS_HELP)
    r.add_argument("--stats-dir", default=None, help=STATS_DIR_HELP)
    r.add_argument("--significance-dir", default=None, help=SIG_DIR_HELP)
    r.add_argument("--file-prefix", default=None, help=PREFIX_HELP)
    # Every overridable flag on `run` defaults to None so cmd_run can tell "not given"
    # from "given". Without that, `pertscan run --config cfg.yaml` would overwrite a
    # YAML top_n_features: 200 with argparse's 100 on every single run. The defaults
    # live in the flags-only branch of cmd_run instead. init's copies of these flags,
    # in _add_common_knobs, keep their real defaults, because cmd_init reads them directly.
    r.add_argument("--top-n", type=int, nargs="+", default=None, dest="top_n_features",
                   help=TOP_N_HELP)
    r.add_argument("--gene-s0", type=_gene_s0, default=None, dest="gene_s0_percentile",
                   help=GENE_S0_HELP)
    r.add_argument("--s0", type=float, default=None, dest="s0_percentile", help=S0_HELP)
    r.add_argument("--min-cells-per-pert", type=int, default=None, dest="min_cells_per_perturbation",
                   help=MIN_CELLS_HELP)
    r.add_argument("--min-cells-per-pert-per-ct", type=int, default=None, dest="min_cells_per_pert_per_ct",
                   help=MIN_CELLS_CT_HELP)
    r.add_argument("--already-normalized", action="store_true", default=None,
                   help="use .X as is (log-normalised expression). Without it (and without "
                        "already_normalized: true in the config) .X is read as raw counts and "
                        "normalised with normalize_total(1e4) + log1p")
    r.add_argument("--exclude-target-gene", action="store_true", default=None,
                   dest="exclude_target_gene",
                   help="drop each perturbation's own target gene (the var_name equal to its "
                        "label) from its candidate features, in the permuted replicates as well "
                        "as the observed one. Off by default.")
    r.add_argument("--no-exclude-target-gene", action="store_false",
                   dest="exclude_target_gene",
                   help="force target-gene exclusion off, overriding a config that "
                        "enables it")
    r.add_argument("--exclude-genes-tsv", default=None, dest="exclude_genes_tsv", metavar="TSV",
                   help="tab-separated file with header 'perturbation<TAB>gene' and an "
                        "optional 'partition' column. Each listed gene is dropped from the "
                        "listed perturbation's candidate features only, in every replicate. A "
                        "typical entry is a gene next to a CRISPRi target that the guide also "
                        "silences. Combines with --exclude-target-gene (the masks are unioned). "
                        "Off by default.")
    r.add_argument("--control-in-shuffle", action="store_true", default=None,
                   dest="control_in_shuffle",
                   help="treat control and perturbed cells as one exchangeable pool when "
                        "permuting (the default)")
    r.add_argument("--no-control-in-shuffle", action="store_false",
                   dest="control_in_shuffle",
                   help="hold the control cells fixed under permutation instead: only the "
                        "non-control labels are shuffled, among the non-control cells")
    r.add_argument("--signed-selection", action="store_true", default=None,
                   dest="signed_selection",
                   help="rank candidate genes by signed d rather than |d|, so a "
                        "perturbation's features come from one direction only "
                        "(default: off, i.e. |d|)")
    r.add_argument("--write-master", action="store_true", default=False,
                   dest="write_master",
                   help="also write the per-replicate distance table, [<prefix>_]master_df.parquet "
                        "(.tsv.gz without a parquet engine). Large, but it is what lets the FDR "
                        "be re-calibrated later without re-running the permutations.")
    r.add_argument("--low-memory", action="store_true", default=None,
                   help="keep X sparse, stream its square in blocks and run the replicates on "
                        "threads, so that big or dense partition levels fit in less RAM. With an "
                        "h5ad path, .X must already be log-normalised (--already-normalized)")
    r.add_argument("--block-size", type=int, default=None,
                   help="rows per streamed block in --low-memory mode (default 8192)")
    r.add_argument("--strata-column", nargs="+", default=None, dest="strata_column",
                   metavar="COL",
                   help="obs column(s) to permute WITHIN (restricted permutation). Give "
                        "several to block on their COMBINATION, e.g. "
                        "`--strata-column mouse batch` holds each perturbation's cell count "
                        "fixed in every (mouse, batch) cell. Run `pertscan diagnose` first. "
                        "It reports whether the labels are confounded, which perturbations "
                        "become immovable, and how much permutation space survives.")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser(
        "diagnose",
        help="is a covariate confounded with the labels, and what would stratifying cost?")
    d.add_argument("--h5ad", required=True, help="input .h5ad (only obs is read)")
    d.add_argument("--partition-column", "--cell-type-column", required=True,
                   dest="cell_type_column", help=PARTITION_HELP)
    d.add_argument("--perturbation-column", required=True, help=PERT_COL_HELP)
    d.add_argument("--control", required=True, help=CONTROL_HELP)
    d.add_argument("--strata-column", required=True, nargs="+", metavar="COL",
                   help="the candidate blocking column(s), such as animal, library or batch. "
                        "Several are assessed as their combination, and each is also "
                        "assessed on its own so you can see which one drives the cost.")
    d.add_argument("--cell-types", nargs="+", default=None,
                   help="partition levels to assess (default: all)")
    d.add_argument("--min-cells-per-pert", type=int, default=40,
                   dest="min_cells_per_perturbation",
                   help="assess only perturbations with at least this many cells in the "
                        "partition level (default 40)")
    d.add_argument("--n-perm", type=int, default=999,
                   help="permutations for the confounding null")
    d.add_argument("--n-reps", type=int, default=1000,
                   help="replicate count you intend to run, to judge permutation space")
    d.add_argument("--min-control-per-stratum", type=int, default=5,
                   help="warn about strata with fewer control cells than this (default 5)")
    d.add_argument("--seed", type=int, default=0,
                   help="seed of the confounding null (default 0)")
    d.add_argument("--out-prefix", default=None,
                   help="write the two tables as <prefix>_per_perturbation.tsv and "
                        "<prefix>_per_stratum.tsv")
    d.set_defaults(func=cmd_diagnose)

    i = sub.add_parser("init", help="generate a config YAML from an h5ad")
    i.add_argument("--h5ad", required=True, help="input .h5ad")
    i.add_argument("--partition-column", "--cell-type-column", required=True,
                   dest="cell_type_column", help=PARTITION_HELP)
    i.add_argument("--perturbation-column", required=True, help=PERT_COL_HELP)
    i.add_argument("--control", required=True, help=CONTROL_HELP)
    i.add_argument("--cell-types", nargs="+", default=None,
                   help="partition levels to test, or omit / 'all'")
    i.add_argument("--out", required=True, help="output config path (e.g. cfg.yaml)")
    _add_common_knobs(i)
    i.set_defaults(func=cmd_init)

    sm = sub.add_parser("simulate",
                        help="plant synthetic perturbations with exact ground truth")
    sm.add_argument("--control-h5ad", required=True,
                    help="control-cell pool, whose .X must hold RAW INTEGER COUNTS")
    sm.add_argument("--out", required=True,
                    help="output directory: truth_perturbation.tsv, truth_gene.tsv, meta.json, "
                         "and simulated.h5ad with --write-h5ad")
    sm.add_argument("--seed", type=int, default=0,
                    help="master seed (default 0). With the same pool, design and numpy version "
                         "it gives the same screen")
    sm.add_argument("--lambdas", type=float, nargs="+", default=None,
                    help="|log2FC| levels to cross (default 1.0)")
    sm.add_argument("--n-affected-genes", type=int, nargs="+", default=None,
                    help="sparsity levels (affected genes per planted arm) to cross (default 200)")
    sm.add_argument("--probe-sizes", type=int, nargs="+", default=[25, 50, 100, 250, 500],
                    help="cells per planted arm, crossed with the effect levels. Also the sizes "
                         "of the null size-probe arms (default 25 50 100 250 500)")
    sm.add_argument("--probes-tsv", default=None,
                    help="explicit probe table (n_cells, n_affected_genes, log2fc"
                         "[, penetrance, name]). Mutually exclusive with --lambdas and "
                         "--n-affected-genes")
    sm.add_argument("--n-control", type=int, default=773,
                    help="cells in the shared control arm (default 773)")
    sm.add_argument("--null-probe-reps", type=int, default=6,
                    help="null arms per probe size (default 6)")
    sm.add_argument("--empirical-sizes", default=None,
                    help="TSV of real arm sizes (column n_cells, else the last column). Null "
                         "arms with sizes drawn from it fill the rest of the pool. Without it "
                         "they take the median planted size")
    sm.add_argument("--min-null-size", type=int, default=25,
                    help="drop empirical sizes below this (default 25). Set it to the min-cells "
                         "filters of the analysis you will run, because arms below those "
                         "filters are dropped downstream")
    sm.add_argument("--penetrance", type=float, default=0.7,
                    help="fraction of a planted arm's cells that carry the effect (default 0.7)")
    sm.add_argument("--n-strata", type=int, default=20,
                    help="expression strata that the affected genes are drawn evenly across "
                         "(default 20)")
    sm.add_argument("--min-detection", type=float, default=0.10,
                    help="a gene can be affected only if it is detected in at least this "
                         "fraction of the pool's cells (default 0.10)")
    sm.add_argument("--max-library-loss", type=float, default=0.25,
                    help="refuse a design whose predicted background library loss exceeds this "
                         "(default 0.25). Raise it to use a larger --target-library-loss")
    sm.add_argument("--target-library-loss", type=float, default=None,
                    help="rescale all keep-probabilities so that the background library loss is "
                         "this fraction, the same for every design. Planted fold changes are "
                         "unchanged (meta.json: ballast_factor). A target above "
                         "--max-library-loss needs that limit raised as well")
    sm.add_argument("--max-planted-fraction", type=float, default=None,
                    help="refuse a design whose fraction of planted arms (among all arms) "
                         "exceeds this")
    sm.add_argument("--matched-null", "--pi0", dest="matched_null", action="store_true",
                    help="build the matched null twin: the same arms, sizes and background "
                         "thinning, but no cell carries an effect, so every arm is null "
                         "(--pi0 is another name for it)")
    sm.add_argument("--perturbation-column", default="perturbation",
                    help="obs column of the arm labels in the simulated screen "
                         "(default perturbation)")
    sm.add_argument("--control-name", default="control",
                    help="label of the control arm (default control)")
    sm.add_argument("--partition-column", default="partition",
                    help="obs column of the screen's single partition level (default partition)")
    sm.add_argument("--partition-value", default="all",
                    help="that level's value (default all)")
    sm.add_argument("--validate", action="store_true",
                    help="run the seven construction gates (A1-A7, see "
                         "pertscan.simulate.validate_simulation), write gate_a.json and "
                         "gate_a_per_perturbation.tsv, and exit non-zero if any fail")
    sm.add_argument("--write-h5ad", action="store_true",
                    help="also write the screen as simulated.h5ad (raw counts), the input for "
                         "pertscan run")
    sm.add_argument("--quiet", dest="verbose", action="store_false",
                    help="print less")
    sm.set_defaults(func=cmd_simulate)

    args = ap.parse_args(argv)
    # `--top-n` is nargs="+", so a single value arrives as [n]. Collapse it back to a scalar
    # so `--top-n 50` keeps the single-metric `l2` output. Only two or more values select the
    # sweep.
    tn = getattr(args, "top_n_features", None)
    if isinstance(tn, list) and len(tn) == 1:
        args.top_n_features = tn[0]
    args.func(args)


if __name__ == "__main__":
    main()
