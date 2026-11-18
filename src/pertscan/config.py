"""Plain-YAML configuration for a pertscan run."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import yaml


def resolve_partition_column(partition_column=None, cell_type_column=None):
    """Accept either name for the partition column; exactly one must be given.

    ``partition_column`` is the primary name. ``cell_type_column`` is accepted as well,
    because cell type is the usual choice and the config key is ``columns.cell_type``.
    Nothing about the implementation is specific to cell types.
    """
    if (partition_column is None) == (cell_type_column is None):
        raise TypeError("give exactly one of partition_column= or cell_type_column= "
                        "(they name the same thing; partition_column is preferred)")
    return partition_column if partition_column is not None else cell_type_column


def _coerce_top_n(value):
    """YAML `top_n_features` may be a scalar or a list; keep the distinction."""
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return int(value)


def _coerce_gene_s0(value):
    """YAML `gene_s0_percentile`: a percentile, or null (also the string "none") for no
    gene-level s0, which ranks genes by the unmoderated Welch t. A missing key is the default, 5."""
    if value is None or (isinstance(value, str) and value.strip().lower() == "none"):
        return None
    return float(value)


@dataclass
class PermTestConfig:
    """A whole run's settings, flat.

    Mirrors the nested YAML that ``load_config`` reads and ``save`` writes; the nesting
    exists only in the file. Field names match ``run_permutation_test``'s keyword arguments
    (``exclude_genes_tsv`` is its ``exclude_genes``), so ``run_permutation_test(cfg.h5ad, ...)``
    in ``cli.cmd_run`` is a direct mapping.
    """
    # data
    h5ad: str
    cell_type_column: str   # the column the analysis is split by (alias partition_column)
    perturbation_column: str
    control_condition: str
    cell_types: Any = "all"                 # list[str] or "all"
    already_normalized: bool = False
    # params
    #: genes per perturbation for the L2 selection. An int runs the single-metric `l2`
    #: path; a list runs a sweep, emitting one `l2_m<n>` metric per entry.
    top_n_features: object = 100
    #: SAM s0 of the gene-selection statistic, as a percentile of the per-gene SE. None turns it
    #: off, so genes are ranked by the unmoderated Welch t.
    gene_s0_percentile: Any = 5
    s0_percentile: float = 5
    control_in_shuffle: bool = True
    # obs column, or list of columns, to permute WITHIN. Several columns block on the
    # COMBINATION of their levels. See diagnostics.assess_strata.
    strata_column: Any = None
    exclude_target_gene: bool = False
    signed_selection: bool = False
    min_cells_per_perturbation: int = 40
    min_cells_per_pert_per_ct: int = 40
    n_reps: int = 1000
    n_jobs: int = -1
    low_memory: bool = False        # keep X sparse, stream X^2 in blocks, run on threads
    block_size: int = 8192          # rows per streamed block in low_memory mode
    # output
    stats_dir: str = "./results/distance_stats"
    significance_dir: str = "./results/significance"
    file_prefix: str = ""
    # TSV (perturbation, gene[, partition]) of extra genes to drop from the listed perturbations'
    # features (pertscan.exclusions). None = off; the saved YAML omits the key when it is None.
    # Declared after the output fields so that their positional order stays fixed.
    exclude_genes_tsv: Any = None
    # Perturbations to test, an allowlist (the control is always kept); None = all. Declared after
    # exclude_genes_tsv for the same reason, and likewise omitted from a saved YAML when None.
    perturbations: Any = None

    def to_yaml_dict(self) -> dict:
        d = {
            "data": {"h5ad": self.h5ad, "already_normalized": self.already_normalized},
            "columns": {"cell_type": self.cell_type_column,
                        "perturbation": self.perturbation_column,
                        "control": self.control_condition},
            "cell_types": self.cell_types,
        }
        # Written only when set, so a config that does not use it has no such key.
        if self.perturbations is not None:
            d["perturbations"] = self.perturbations
        d.update({
            "params": {
                "top_n_features": self.top_n_features,
                "gene_s0_percentile": self.gene_s0_percentile,
                "s0_percentile": self.s0_percentile,
                "control_in_shuffle": self.control_in_shuffle,
                "strata_column": self.strata_column,
                "exclude_target_gene": self.exclude_target_gene,
                "signed_selection": self.signed_selection,
                "min_cells_per_perturbation": self.min_cells_per_perturbation,
                "min_cells_per_pert_per_ct": self.min_cells_per_pert_per_ct,
                "n_reps": self.n_reps,
                "n_jobs": self.n_jobs,
                "low_memory": self.low_memory,
                "block_size": self.block_size,
            },
            "output": {"stats_dir": self.stats_dir,
                       "significance_dir": self.significance_dir,
                       "file_prefix": self.file_prefix},
        })
        # Written only when set, so a config that does not use it has no such key.
        if self.exclude_genes_tsv is not None:
            d["params"]["exclude_genes_tsv"] = self.exclude_genes_tsv
        return d

    def save(self, path):
        with open(path, "w") as f:
            yaml.safe_dump(self.to_yaml_dict(), f, sort_keys=False, default_flow_style=False)


def load_config(path) -> PermTestConfig:
    """Load a nested pertscan YAML into a flat :class:`PermTestConfig`."""
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    data = d.get("data", {}) or {}
    cols = d.get("columns", {}) or {}
    params = d.get("params", {}) or {}
    out = d.get("output", {}) or {}

    missing = [k for k, v in {"data.h5ad": data.get("h5ad"),
                              "columns.cell_type": cols.get("cell_type"),
                              "columns.perturbation": cols.get("perturbation"),
                              "columns.control": cols.get("control")}.items() if v is None]
    if missing:
        raise ValueError(f"config missing required keys: {missing}")

    return PermTestConfig(
        h5ad=data["h5ad"],
        already_normalized=bool(data.get("already_normalized", False)),
        cell_type_column=cols["cell_type"],
        perturbation_column=cols["perturbation"],
        control_condition=cols["control"],
        cell_types=d.get("cell_types", "all"),
        perturbations=d.get("perturbations", None),
        top_n_features=_coerce_top_n(params.get("top_n_features", 100)),
        gene_s0_percentile=_coerce_gene_s0(params.get("gene_s0_percentile", 5)),
        s0_percentile=float(params.get("s0_percentile", 5)),
        control_in_shuffle=bool(params.get("control_in_shuffle", True)),
        strata_column=params.get("strata_column", None),
        exclude_target_gene=params.get("exclude_target_gene", False),
        exclude_genes_tsv=params.get("exclude_genes_tsv", None),
        signed_selection=bool(params.get("signed_selection", False)),
        min_cells_per_perturbation=int(params.get("min_cells_per_perturbation", 40)),
        min_cells_per_pert_per_ct=int(params.get("min_cells_per_pert_per_ct", 40)),
        n_reps=int(params.get("n_reps", 1000)),
        n_jobs=int(params.get("n_jobs", -1)),
        low_memory=bool(params.get("low_memory", False)),
        block_size=int(params.get("block_size", 8192)),
        stats_dir=out.get("stats_dir", "./results/distance_stats"),
        significance_dir=out.get("significance_dir", "./results/significance"),
        file_prefix=out.get("file_prefix", ""),
    )
