"""pertscan — distance-based, permutation-null perturbation significance testing.

For each (cell type, perturbation) it computes an L2 centroid distance on the pair's
top-N DE genes and calibrates it against a Monte-Carlo label-permutation null, yielding a
SAM-style z-score and permutation q-value (``qval_l2_sam``).

Quick start
-----------
>>> from pertscan import run_permutation_test
>>> res = run_permutation_test("data.h5ad", cell_type_column="cell_type",
...         perturbation_column="perturbation", control_condition="control")
>>> res.sam_fdr_df.head()
>>> res.write(stats_dir="stats", significance_dir="significance")
"""
from .config import PermTestConfig, load_config
from .driver import PermTestResult, run_permutation_test
from .stats import compute_sam_fdr

from .diagnostics import assess_strata, StrataReport  # noqa: E402
from .outputs import detect_partition_column  # noqa: E402

__all__ = [
    "assess_strata",
    "detect_partition_column",
    "StrataReport",
    "run_permutation_test",
    "PermTestResult",
    "PermTestConfig",
    "load_config",
    "compute_sam_fdr",
]
__version__ = "0.1.0"
