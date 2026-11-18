"""Correctness of the synthetic-perturbation generator.

These run in seconds on a synthetic Poisson matrix and are the gate that the planted
ground truth is what the design says it is. Any benchmark built on the simulator rests on
the claims under test:

* every non-penetrant cell gets an IDENTICAL tau, so nulls stay exchangeable
* the penetrant/background count ratio is exactly 2^lambda
* multi-perturbation thinning composes, and depletion does NOT compound
* up/down signs balance expression MASS, not just gene count
"""
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

import anndata as ad
import pandas as pd

from pertscan.simulate import (
    Probe, balance_signs, build_tau, cross_probes, make_streams, predict_library_loss,
    simulate, thin_counts, validate_simulation)

CONTROL = "Non_target"


def _crossed_call(counts, idx, *, n_affected_genes, lambdas, probe_sizes, null_probe_reps,
                  empirical_sizes, pi0=False, **kw):
    """simulate() on a design given as a crossing of sparsity or magnitude with cell counts.

    The library takes an EXPLICIT probe list; these tests describe the design by crossing
    sparsity-or-magnitude with cell counts. `cross_probes` builds that crossing in its fixed
    order, which is what keeps the RNG streams aligned.
    """
    S = n_affected_genes if isinstance(n_affected_genes, (list, tuple)) else [n_affected_genes]
    pool = ad.AnnData(counts, obs=pd.DataFrame(index=list(idx)),
                      var=pd.DataFrame(index=[f"g{i}" for i in range(counts.shape[1])]))
    return simulate(pool, cross_probes(log2fc=lambdas, n_affected_genes=S, n_cells=probe_sizes),
                    null_probe_sizes=[int(n) for n in probe_sizes
                                      for _ in range(null_probe_reps)],
                    filler_sizes=empirical_sizes, matched_null=pi0,
                    perturbation_column="sim_pert", control_name=CONTROL,
                    partition_column="predicted_group", partition_value="sim", **kw)


def _pool_adata(seed=11):
    """The Poisson fixture as an AnnData, which is what simulate() takes."""
    X, _ = _pool(seed=seed)
    return ad.AnnData(X, obs=pd.DataFrame(index=[f"c{i}" for i in range(N_CELLS)]),
                      var=pd.DataFrame(index=[f"g{i}" for i in range(N_GENES)]))

N_CELLS, N_GENES = 4000, 300


def _pool(seed=0, rate=40.0):
    """Poisson counts with a heavy-tailed per-gene rate, like real UMI data."""
    rng = np.random.default_rng(seed)
    mu = rate * np.exp(rng.normal(0, 1.2, size=N_GENES))
    X = rng.poisson(mu[None, :], size=(N_CELLS, N_GENES)).astype(np.int32)
    return sp.csr_matrix(X), mu


# ---------------------------------------------------------------------------------------
# tau construction
# ---------------------------------------------------------------------------------------

def test_single_perturbation_reduces_to_the_two_arm_recipe():
    """Up-gene -> the background (i.e. the control arm) is thinned, the perturbed arm is not.
    Down-gene -> only the perturbed arm is thinned."""
    tau = build_tau(n_genes=4, effects=[(1, 0, 1.0), (1, 1, -1.0)], n_planted=1)
    assert tau[1, 0] == pytest.approx(1.0)      # up: penetrant untouched ...
    assert tau[0, 0] == pytest.approx(0.5)      # ... background thinned by 2^-1
    assert tau[0, 1] == pytest.approx(1.0)      # down: background untouched ...
    assert tau[1, 1] == pytest.approx(0.5)      # ... penetrant thinned
    assert tau[0, 2] == tau[1, 2] == 1.0        # unaffected genes untouched


@pytest.mark.parametrize("lam", [0.25, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("sign", [1, -1])
def test_tau_ratio_is_exactly_two_to_the_lambda(lam, sign):
    tau = build_tau(n_genes=2, effects=[(1, 0, sign * lam)], n_planted=1)
    assert tau[1, 0] / tau[0, 0] == pytest.approx(2.0 ** (sign * lam))


def test_composition_over_perturbations_sharing_a_gene():
    """Two perturbations wanting the same gene moved in opposite directions must BOTH get
    their exact ratio, and every other arm must stay null on it."""
    tau = build_tau(n_genes=1, effects=[(1, 0, 1.5), (2, 0, -0.75)], n_planted=3)
    assert tau[1, 0] / tau[0, 0] == pytest.approx(2.0 ** 1.5)
    assert tau[2, 0] / tau[0, 0] == pytest.approx(2.0 ** -0.75)
    assert tau[3, 0] / tau[0, 0] == pytest.approx(1.0)      # untouched arm stays null


def test_depletion_does_not_compound_across_perturbations():
    """Background depletion must be 2^-lam_max, NOT the product over perturbations.

    This is what lets the design scale to many planted perturbations at once.
    """
    lams = [1.0, 2.0, 0.5]
    tau = build_tau(n_genes=1, effects=[(j, 0, lam) for j, lam in enumerate(lams, 1)],
                    n_planted=len(lams))
    assert tau[0, 0] == pytest.approx(2.0 ** -max(lams))
    assert tau[0, 0] > np.prod([2.0 ** -l for l in lams])   # strictly less depleted


def test_tau_never_exceeds_one_and_the_max_is_one():
    """Binomial validity, and the rescale must be least-lossy (some cell keeps everything)."""
    rng = np.random.default_rng(0)
    effects = [(int(rng.integers(1, 6)), int(g), float(rng.choice([-1, 1]) * rng.uniform(0.2, 2)))
               for g in rng.choice(50, size=80, replace=True)]
    tau = build_tau(n_genes=50, effects=effects, n_planted=5)
    assert (tau <= 1.0 + 1e-12).all()
    assert np.allclose(tau.max(axis=0), 1.0)


# ---------------------------------------------------------------------------------------
# sign balance
# ---------------------------------------------------------------------------------------

def test_signs_balance_expression_mass_not_just_count():
    """A heavy-tailed gene pool must still come out mass-balanced -- this is what keeps the
    library balanced, and an imbalance would shift EVERY gene after normalisation."""
    _, mu = _pool(seed=3)
    rng = np.random.default_rng(0)
    genes = rng.choice(N_GENES, size=120, replace=False)
    sign, up, down = balance_signs(genes, mu, rng)
    assert sum(1 for v in sign.values() if v > 0) == 60      # exact count balance
    assert abs(up - down) / mu.sum() < 1e-3                  # and mass balance
    # a naive random assignment on the same genes is typically far worse
    rand = rng.choice([-1, 1], size=len(genes))
    naive = abs(mu[genes][rand > 0].sum() - mu[genes][rand < 0].sum()) / mu.sum()
    assert abs(up - down) / mu.sum() < naive


# ---------------------------------------------------------------------------------------
# thinning
# ---------------------------------------------------------------------------------------

def test_thinning_recovers_the_target_ratio_in_raw_counts():
    """The ground-truth check, in COUNT space: mean(penetrant)/mean(background) == 2^lambda.

    Deliberately NOT checked on log1p(CP10K) values -- that mean responds sub-logarithmically
    to tau and would fail for a perfectly correct generator.
    """
    counts, mu = _pool(seed=1)
    rng = np.random.default_rng(7)
    grp = rng.integers(0, 2, size=N_CELLS).astype(np.int32)   # 0 background, 1 penetrant
    lam = np.where(np.arange(N_GENES) % 2 == 0, 1.0, -0.5)
    tau = build_tau(N_GENES, [(1, g, float(lam[g])) for g in range(N_GENES)], n_planted=1)
    thinned = thin_counts(counts, grp, tau, rng)

    m_bg = np.asarray(thinned[grp == 0].mean(axis=0)).ravel()
    m_pen = np.asarray(thinned[grp == 1].mean(axis=0)).ravel()
    obs = np.log2(m_pen / m_bg)
    # regress observed on target; slope 1 / intercept 0 is the correctness criterion
    slope, intercept = np.polyfit(lam, obs, 1)
    assert slope == pytest.approx(1.0, abs=0.03), f"slope {slope}"
    assert intercept == pytest.approx(0.0, abs=0.02), f"intercept {intercept}"


def test_thinning_leaves_untouched_genes_alone():
    counts, _ = _pool(seed=2)
    rng = np.random.default_rng(0)
    grp = np.zeros(N_CELLS, dtype=np.int32)
    tau = build_tau(N_GENES, [(1, 0, 1.0)], n_planted=1)      # only gene 0 is affected
    thinned = thin_counts(counts, grp, tau, rng)
    assert (thinned[:, 1:].toarray() == counts[:, 1:].toarray()).all()


def test_predicted_library_loss_matches_the_realised_one():
    counts, mu = _pool(seed=4)
    rng = np.random.default_rng(0)
    tau = build_tau(N_GENES, [(1, g, 1.0) for g in range(0, N_GENES, 3)], n_planted=1)
    pred = predict_library_loss(np.asarray(counts.mean(axis=0)).ravel(), tau[0])
    thinned = thin_counts(counts, np.zeros(N_CELLS, np.int32), tau, rng)
    realised = 1.0 - thinned.sum() / counts.sum()
    assert realised == pytest.approx(pred, abs=0.005)


# ---------------------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------------------

def _generate_small(pi0=False, seed=0):
    return simulate(_pool_adata(), cross_probes(log2fc=[0.5, 1.0], n_affected_genes=[20],
                                                n_cells=[25, 100]),
                    master_seed=seed, n_control=200,
                    null_probe_sizes=[25, 25, 100, 100],
                    filler_sizes=np.array([80, 100, 120]), penetrance=0.7, n_strata=5,
                    min_detection=0.0, matched_null=pi0, max_library_loss=0.9,
                    perturbation_column="sim_pert", control_name=CONTROL,
                    partition_column="predicted_group", partition_value="sim",
                    verbose=False)


def test_background_cells_are_exchangeable():
    """THE load-bearing property: control cells, null-perturbation cells and escapers must
    all sit in the same tau group, so any detection on a null is a false positive."""
    adata, pert, _, meta = _generate_small()
    obs = adata.obs
    planted = set(pert.loc[pert.is_planted, "perturbation"])
    background = ~obs.is_penetrant.values
    assert background.sum() > 0
    # every escaper belongs to a planted arm yet is background
    escapers = obs.sim_pert.isin(planted).values & background
    assert escapers.sum() > 0, "penetrance < 1 must leave escapers"
    assert meta["pi1"] == pytest.approx(len(planted) / meta["K"])


def test_arms_are_disjoint_and_sized_as_planned():
    adata, pert, _, meta = _generate_small()
    counts = adata.obs.sim_pert.value_counts()
    for row in pert.itertuples():
        assert counts[row.perturbation] == row.n_cells, row.perturbation
    assert counts.get("Non_target") == meta["n_control"]
    assert counts.sum() == meta["n_pool"]                    # a partition, no cell reused


def test_perturbation_labels_survive_pertscans_filters():
    """pertscan drops labels containing '+' or in a fixed INVALID set -- SILENTLY."""
    invalid = {"NaN", "unassigned", "multiple", "nan", "None"}
    adata, _, _, _ = _generate_small()
    for name in adata.obs.sim_pert.cat.categories:
        assert "+" not in name and name not in invalid, name


def test_pi0_twin_shares_the_design_but_plants_nothing():
    """The matched twin must have identical labels and sizes so the permutation pool is the
    same -- it differs only in that no cell is penetrant."""
    a1, p1, _, _ = _generate_small(pi0=False)
    a0, p0, _, _ = _generate_small(pi0=True)
    assert (a1.obs.sim_pert.astype(str).values
            == a0.obs.sim_pert.astype(str).values).all()
    assert list(p1.n_cells) == list(p0.n_cells)
    assert a1.obs.is_penetrant.sum() > 0
    assert a0.obs.is_penetrant.sum() == 0
    assert not p0.is_planted.any()
    # ... and the twin must carry the SAME background depletion, or a difference in the
    # nulls' z would confound leakage with sequencing depth
    bg1 = a1.obs.n_umi_after.values[~a1.obs.is_penetrant.values]
    bg0 = a0.obs.n_umi_after.values[~a0.obs.is_penetrant.values]
    assert np.median(bg0) == pytest.approx(np.median(bg1), rel=0.02)
    assert np.median(bg0) < np.median(a0.obs.n_umi_before.values)   # thinning did happen


def test_penetrance_is_realised():
    adata, pert, _, _ = _generate_small()
    planted = pert.loc[pert.is_planted]
    for row in planted.itertuples():
        m = adata.obs.sim_pert.values == row.perturbation
        assert adata.obs.is_penetrant.values[m].mean() == pytest.approx(0.7, abs=0.05)


def test_streams_are_independent_across_seeds():
    """Different master seeds must give genuinely different designs: a generator that reused
    one seed would draw the same arms for every screen."""
    s0, s1 = make_streams(0), make_streams(1)
    for name in ("arms", "genes", "signs"):
        assert s0[name].integers(0, 2 ** 40) != s1[name].integers(0, 2 ** 40)
    # Different seeds also draw a different number of realistic nulls, so the two datasets
    # need not even be the same size -- compare which cells landed in the control arm.
    a, b = _generate_small(seed=0)[0], _generate_small(seed=1)[0]
    ctrl_a = set(a.obs_names[a.obs.sim_pert.astype(str) == "Non_target"])
    ctrl_b = set(b.obs_names[b.obs.sim_pert.astype(str) == "Non_target"])
    assert len(ctrl_a) == len(ctrl_b) > 0
    assert ctrl_a != ctrl_b


def test_library_loss_guardrail_aborts():
    counts, _ = _pool(seed=5)
    idx = np.array([f"c{i}" for i in range(N_CELLS)], dtype=object)
    with pytest.raises(ValueError, match="library loss"):
        _crossed_call(counts, idx, master_seed=0, n_affected_genes=60, lambdas=[3.0],
                 probe_sizes=[100], n_control=200, null_probe_reps=1,
                 empirical_sizes=np.array([100]), n_strata=5, min_detection=0.0,
                 max_library_loss=0.01, verbose=False)


# ---------------------------------------------------------------------------------------
# sparsity-within design: sparsity crossed WITHIN a screen, so one top-N must serve sparse and
# broad arms
# ---------------------------------------------------------------------------------------

def _generate_mixed(seed=0, sparsities=(1, 10, 100), lam=1.0):
    return simulate(_pool_adata(), cross_probes(log2fc=[lam], n_affected_genes=list(sparsities),
                                                n_cells=[25, 100]),
                    master_seed=seed, n_control=200,
                    null_probe_sizes=[25, 25, 100, 100],
                    filler_sizes=np.array([80, 100, 120]), penetrance=0.7, n_strata=5,
                    min_detection=0.0, max_library_loss=0.95,
                    perturbation_column="sim_pert", control_name=CONTROL,
                    partition_column="predicted_group", partition_value="sim",
                    verbose=False)


def test_per_probe_sparsity_is_honoured():
    """Each planted arm must carry EXACTLY the number of affected genes its cell specifies --
    this is the whole point of the sparsity-within design."""
    sparsities, sizes = (1, 10, 100), (25, 100)
    _, pert, gene, _ = _generate_mixed(sparsities=sparsities)
    planted = pert[pert.is_planted]
    assert len(planted) == len(sparsities) * len(sizes)
    # the design table says what each arm should have ...
    assert sorted(planted.n_affected_genes) == sorted(list(sparsities) * len(sizes))
    # ... and the realised gene table must agree, arm by arm
    got = gene.groupby("perturbation").size()
    for row in planted.itertuples():
        assert got[row.perturbation] == row.n_affected_genes, row.perturbation
    # every (sparsity, cells) cell present exactly once
    cells = set(zip(planted.n_affected_genes, planted.n_cells))
    assert cells == {(S, n) for S in sparsities for n in sizes}


def test_mixed_screen_holds_one_magnitude():
    _, pert, _, meta = _generate_mixed(lam=0.5)
    planted = pert[pert.is_planted]
    assert set(planted.lambda_log2fc.abs().round(6)) == {0.5}
    assert meta["crossing"] == "sparsity_x_cells"



def test_scalar_sparsity_still_gives_the_magnitude_within_crossing():
    """A single sparsity gives the magnitude-within design, with magnitude varied within the
    screen and the crossing recorded as magnitude_x_cells."""
    _, pert, _, meta = _generate_small()
    planted = pert[pert.is_planted]
    assert set(planted.n_affected_genes) == {20}          # the scalar passed by _generate_small
    assert len(set(planted.lambda_log2fc.abs())) == 2     # magnitude varies within the screen
    assert meta["crossing"] == "magnitude_x_cells"


# ---------------------------------------------------------------------------------------
# ballast: hold sequencing depth constant across datasets without touching the effects
# ---------------------------------------------------------------------------------------

def test_ballast_preserves_every_planted_ratio_exactly():
    """Scaling the whole tau matrix by a constant cancels in every penetrant/background
    ratio, so a ballasted design must plant EXACTLY the same fold changes at a lower depth.
    This is what lets sparsity be compared free of its depletion."""
    counts, _ = _pool(seed=11)
    idx = np.array([f"c{i}" for i in range(N_CELLS)], dtype=object)
    kw = dict(master_seed=0, n_affected_genes=20, lambdas=[0.5, 1.0],
              probe_sizes=[25, 100], n_control=200, null_probe_reps=2,
              empirical_sizes=np.array([80, 100, 120]), penetrance=0.7, n_strata=5,
              min_detection=0.0, max_library_loss=0.95, verbose=False)
    _, _, g_plain, m_plain = _crossed_call(counts, idx, **kw)
    _, _, g_ball, m_ball = _crossed_call(counts, idx, target_library_loss=0.30, **kw)

    # the DESIGN is untouched: same arms, same genes, same target fold changes
    assert list(g_plain.perturbation) == list(g_ball.perturbation)
    assert list(g_plain.gene_index) == list(g_ball.gene_index)
    assert np.allclose(g_plain.lambda_log2fc, g_ball.lambda_log2fc)
    # and the REALISED ratio each cell will see is identical to machine precision
    assert np.allclose(g_plain.expected_count_ratio, g_ball.expected_count_ratio, rtol=1e-12)
    # while the depth is not
    assert m_ball["ballast_factor"] < 1.0
    assert m_ball["predicted_library_loss"] == pytest.approx(0.30, abs=1e-6)
    assert m_ball["median_library_after"] < m_plain["median_library_after"]


def test_ballast_refuses_to_add_depth():
    """A design already more depleted than the target cannot be lifted -- tau is a
    keep-probability, so ballast can only ever remove counts."""
    counts, _ = _pool(seed=11)
    idx = np.array([f"c{i}" for i in range(N_CELLS)], dtype=object)
    with pytest.raises(ValueError, match="can only ADD depletion"):
        _crossed_call(counts, idx, master_seed=0, n_affected_genes=200, lambdas=[2.0],
                 probe_sizes=[100], n_control=200, null_probe_reps=1,
                 empirical_sizes=np.array([100]), n_strata=5, min_detection=0.0,
                 max_library_loss=0.95, target_library_loss=0.001, verbose=False)


def test_ballast_equalises_depth_across_different_sparsities():
    """The point of the mechanism: two designs with very different natural depletion end at
    the SAME realised depth, so a sparsity comparison is no longer a depth comparison."""
    counts, _ = _pool(seed=11)
    idx = np.array([f"c{i}" for i in range(N_CELLS)], dtype=object)
    kw = dict(master_seed=0, lambdas=[1.0], probe_sizes=[100], n_control=200,
              null_probe_reps=2, empirical_sizes=np.array([100]), n_strata=5,
              min_detection=0.0, max_library_loss=0.95, verbose=False)
    sparse = _crossed_call(counts, idx, n_affected_genes=5, target_library_loss=0.30, **kw)[3]
    broad = _crossed_call(counts, idx, n_affected_genes=150, target_library_loss=0.30, **kw)[3]
    assert sparse["predicted_library_loss"] == pytest.approx(0.30, abs=1e-6)
    assert broad["predicted_library_loss"] == pytest.approx(0.30, abs=1e-6)
    # they needed very different ballast to get there, which is the confound being removed
    assert sparse["ballast_factor"] < broad["ballast_factor"]


# ---------------------------------------------------------------------------------------
# the tutorial's spine, so it cannot rot silently
# ---------------------------------------------------------------------------------------

def test_simulate_then_run_permutation_test():
    """simulate -> run_permutation_test -> score against truth, the whole point of the package.

    Asserts only what must hold, which is that the planted arms rank above the nulls by z.
    Anything stronger would be a power claim, and power is for a benchmark to measure, not
    this test.
    """
    from pertscan import run_permutation_test

    screen = simulate(_pool_adata(), cross_probes(log2fc=[2.0], n_affected_genes=[60],
                                                  n_cells=[100, 200]),
                      master_seed=0, n_control=300, null_probe_sizes=[100, 200],
                      filler_sizes=np.array([100, 150]), n_strata=5, min_detection=0.0,
                      max_library_loss=0.95, perturbation_column="sim_pert",
                      control_name=CONTROL, partition_column="predicted_group",
                      partition_value="sim", verbose=False)
    res = run_permutation_test(screen.adata, **screen.pertscan_kwargs(),
                               top_n_features=100, n_reps=50, n_jobs=1, verbose=False)
    sam = res.sam_fdr_df.merge(
        screen.perturbation_truth[["perturbation", "is_planted"]], on="perturbation")
    planted = sam.loc[sam.is_planted, "z_l2"]
    nulls = sam.loc[~sam.is_planted, "z_l2"]
    assert len(planted) == 2 and len(nulls) > 5
    assert planted.min() > nulls.max(), (
        f"planted arms did not separate from nulls: planted z {planted.tolist()}, "
        f"max null z {nulls.max():.2f}")


def test_pertscan_kwargs_lowers_the_min_cell_filter_to_the_smallest_arm():
    """pertscan defaults min_cells_per_perturbation to 40, which would silently DROP a
    designed 25-cell probe. The screen knows its own smallest arm, so it sets the filter."""
    screen = _generate_small()
    kw = screen.pertscan_kwargs()
    assert kw["min_cells_per_perturbation"] == min(screen.perturbation_truth.n_cells)
    assert kw["min_cells_per_perturbation"] <= 25
    assert kw["already_normalized"] is False, "pertscan must do its own CP10K+log1p on raw counts"


# ---------------------------------------------------------------------------------------
# gate thresholds
#
# validate_simulation() declares a threshold for every gate. A threshold hardcoded in the
# body would let a caller pass a value and have it silently ignored -- a gate that looks
# configured and is not, which is worse than one that is openly fixed. These pin each
# declared threshold to the verdict it is supposed to control.
# ---------------------------------------------------------------------------------------

def _validated_screen():
    probes = [Probe(n_cells=200, n_affected_genes=30, log2fc=lam) for lam in (0.5, 1.0)]
    return simulate(_pool_adata(), probes, master_seed=3, n_control=600,
                    n_strata=5, min_detection=0.0, verbose=False)


@pytest.mark.parametrize("gate, strict, loose", [
    ("A4_spillover", dict(max_spillover=0.0), dict(max_spillover=1e9)),
    ("A5_depletion_budget", dict(min_library_retained=1.01), dict(min_library_retained=0.0)),
    ("A6_penetrance", dict(penetrance_tol=0.0), dict(penetrance_tol=1.0)),
    ("A3_library_balance", dict(max_library_z=0.0), dict(max_library_z=1e9)),
])
def test_each_declared_threshold_actually_controls_its_gate(gate, strict, loose):
    screen = _validated_screen()
    assert not validate_simulation(screen, verbose=False, **strict).checks[gate]["ok"], (
        f"{gate} passed under {strict} -- the threshold is being ignored, so callers who "
        f"tighten it get a false PASS")
    assert validate_simulation(screen, verbose=False, **loose).checks[gate]["ok"], (
        f"{gate} failed under {loose} -- the threshold is being ignored")


def test_a2_intercept_tolerance_never_tightens_below_the_caller_s_value():
    """The intercept is judged against max(max_intercept, 2*SE), so it can only ever be
    looser than what the caller asked for -- never silently stricter."""
    screen = _validated_screen()
    for max_intercept in (0.001, 0.02, 0.5):
        c = validate_simulation(screen, verbose=False,
                                max_intercept=max_intercept).checks["A2_count_ratio_recovery"]
        assert c["intercept_tolerance"] >= max_intercept - 1e-12, (
            f"tolerance {c['intercept_tolerance']} is tighter than the requested "
            f"{max_intercept}")


def test_a2_slope_range_controls_its_gate():
    screen = _validated_screen()
    assert not validate_simulation(
        screen, verbose=False,
        slope_range=(1.5, 2.0)).checks["A2_count_ratio_recovery"]["ok"]
    assert validate_simulation(
        screen, verbose=False,
        slope_range=(0.0, 10.0)).checks["A2_count_ratio_recovery"]["ok"]
