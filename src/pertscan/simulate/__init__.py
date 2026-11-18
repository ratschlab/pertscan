"""Plant synthetic perturbations with exact ground truth on a real control pool.

Why simulate at all: on real data you can compare methods to each other, but you cannot check
whether a reported FDR is the realised one, because you do not know which perturbations are real.
Here you do. Cells come from ONE population and are assigned to arms at random, so every gene is
null unless an effect is planted, and effects are planted by binomial thinning of raw UMI counts
*before* preprocessing -- so a planted effect passes through normalisation exactly as a real one
would.

    from pertscan import run_permutation_test
    from pertscan.simulate import Probe, simulate, validate_simulation

    sim = simulate(pool, [Probe(n_cells=100, n_affected_genes=50, log2fc=1.0)],
                   master_seed=0, n_control=400)
    validate_simulation(sim)                       # the construction planted what it claims
    res = run_permutation_test(sim.adata, **sim.pertscan_kwargs(), n_reps=200)
    # sim.perturbation_truth tells you which calls were right
"""
from __future__ import annotations

from .design import Probe, assign_arms, cross_probes, plan_sizes, read_probes_tsv
from .generator import SimulatedScreen, simulate
from .genes import balance_signs, draw_affected_genes, expression_strata
from .pool import check_count_pool, load_control_pool, pool_fingerprint
from .rng import STREAM_NAMES, make_streams, stream_fingerprint
from .thin import apply_ballast, build_tau, predict_library_loss, thin_counts
from .validate import GateReport, validate_simulation

__all__ = [
    "Probe", "SimulatedScreen", "simulate", "cross_probes", "read_probes_tsv",
    "load_control_pool", "validate_simulation", "GateReport",
    # lower-level pieces, exposed for code that builds or inspects a screen step by step
    "plan_sizes", "assign_arms", "expression_strata", "draw_affected_genes", "balance_signs",
    "build_tau", "predict_library_loss", "apply_ballast", "thin_counts",
    "make_streams", "stream_fingerprint", "STREAM_NAMES",
    "check_count_pool", "pool_fingerprint",
]
