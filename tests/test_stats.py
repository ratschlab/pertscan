"""``compute_sam_fdr``, the q-value layer behind ``qval_l2_sam``.

``stats.py`` warns that changing the threshold sweep or tie handling of ``compute_sam_fdr``
changes every q-value. These tests pin the current values. They run on small synthetic
inputs and need no data outside this repository.

The expected values in ``test_golden_case`` are derived by hand in the comments, not
copied from a run of the code they protect. A golden value minted from its own
implementation certifies nothing.

**If one of these fails, the q-values moved.** Do not update the expected numbers
without deciding, explicitly, that the move is correct.

The single most important assertion here is that there is no pi0 estimate. This is the
plain SAM ratio E[V(t)]/R(t) with pi0 implicitly 1, which is conservative. Adding a pi0
estimate looks like a natural, standard change to this function, and it would shift every
q-value downward.
"""
import numpy as np
import pandas as pd
import pytest

from pertscan import compute_sam_fdr


def frame(spec, partition="A", n_cells=100, partition_col="cell_type", metric="l2"):
    """{pert: (observed, [nulls...])} -> the long master_df the function consumes."""
    rows = []
    for pert, (obs, nulls) in spec.items():
        rows.append({"n_cells": n_cells, partition_col: partition,
                     "perturbation": pert, metric: obs, "rep": 1})
        for rep, v in enumerate(nulls, start=2):
            rows.append({"n_cells": n_cells, partition_col: partition,
                         "perturbation": pert, metric: v, "rep": rep})
    return pd.DataFrame(rows)


# The golden fixture, derived by hand:
#
#   P1 obs 10, nulls 1..5   -> null_mean 3, deviations -2..2, ddof=1 -> std sqrt(2.5)
#   P2 obs  6, nulls 1..5   -> null_mean 3,                            std sqrt(2.5)
#   P3 obs  5, nulls 2..6   -> null_mean 4,                            std sqrt(2.5)
#   P4 obs  5, nulls 2..6   -> null_mean 4,                            std sqrt(2.5)
#
# All four stds are equal, so s0 = sqrt(2.5) at ANY percentile, and the denominator
# null_std + s0 is 2*sqrt(2.5) = sqrt(10). Hence z = [7, 3, 1, 1] / sqrt(10).
#
# Every rep moves all four perturbations together, so z_null per rep is one of
# {-2,-1,0,1,2}/sqrt(10) across all four columns. At the smallest threshold
# t = 1/sqrt(10):  R(t) = 4  (P3 and P4 hit it exactly, which is what pins `>=`),
# per-rep null counts are [0,0,0,4,4], so V_hat = 8/5 = 1.6 and FDR = 1.6/4 = 0.4.
GOLDEN = {"P1": (10, [1, 2, 3, 4, 5]),
          "P2": (6,  [1, 2, 3, 4, 5]),
          "P3": (5,  [2, 3, 4, 5, 6]),
          "P4": (5,  [2, 3, 4, 5, 6])}

SQRT10 = np.sqrt(10.0)


@pytest.fixture
def golden():
    df, s0 = compute_sam_fdr(frame(GOLDEN))
    return df.sort_values("perturbation").reset_index(drop=True), s0


def test_golden_case(golden):
    df, s0 = golden

    assert np.allclose(df["null_mean_l2"], [3, 3, 4, 4])
    # ddof=1. With ddof=0 this would be sqrt(2).
    assert np.allclose(df["null_std_l2"], np.sqrt(2.5))
    assert np.allclose(list(s0.values())[0], np.sqrt(2.5))

    assert np.allclose(df["z_l2"], np.array([7, 3, 1, 1]) / SQRT10)
    # z_no_s0 divides by null_std + 1e-10 instead of null_std + s0; here s0 == null_std,
    # so dropping it exactly doubles z.
    assert np.allclose(df["z_no_s0_l2"], 2 * df["z_l2"])


def test_the_fdr_ratio_is_pinned_exactly(golden):
    """0.4 = 1.6/4. This one number discriminates between several plausible variants.

    `>` instead of `>=`      -> per-rep counts [0,0,0,0,4], V=0.8, q=0.2
    (V+1)/(R+1)              -> 2.6/5 = 0.52
    median instead of mean V -> 0/4   = 0.0
    ANY pi0 < 1 scaling      -> strictly below 0.4
    """
    df, _ = golden
    assert np.allclose(df["qval_l2_sam"], [0.0, 0.0, 0.4, 0.4])


def test_the_strongest_effect_reaches_exactly_zero(golden):
    """The clearest calls get q = 0 exactly. No floor is applied to q."""
    df, _ = golden
    assert df.loc[df.perturbation == "P1", "qval_l2_sam"].item() == 0.0


def test_ties_share_one_qvalue(golden):
    """P3 and P4 have identical z, so searchsorted(side='left') must give them one q.

    Switching to side='right' breaks this. De-duplicating `thresholds` does NOT, although
    the warning in stats.py might suggest it. fdr(t) depends on t alone, so a repeated
    threshold contributes an identical entry. min-accumulate is idempotent over equal values,
    and searchsorted maps every tied z to the same index either way. With
    `np.unique(...)[::-1]` in place of `np.sort(...)[::-1]`, every test in this file still
    passes. The tie handling that matters is the searchsorted side, not the duplicates.
    """
    df, _ = golden
    p3, p4 = (df.loc[df.perturbation == p, "qval_l2_sam"].item() for p in ("P3", "P4"))
    assert p3 == p4


def test_matches_an_independent_implementation():
    """A restatement of the definition, written from the docstring rather than the code.

    This is not a second opinion on the definition. If the two disagree, stats.py is
    authoritative and this reference is wrong. What it catches is the pandas
    pivot/groupby machinery drifting during a refactor.
    """
    rng = np.random.default_rng(0)
    perts = [f"P{i}" for i in range(12)]
    spec = {p: (float(rng.normal(3, 2)), list(rng.normal(0, 1, size=50))) for p in perts}
    got, _ = compute_sam_fdr(frame(spec), s0_percentile=5)
    got = got.set_index("perturbation").sort_index()

    obs = np.array([spec[p][0] for p in sorted(perts)])
    nulls = np.array([spec[p][1] for p in sorted(perts)]).T        # (rep, pert)
    mean, std = nulls.mean(0), nulls.std(0, ddof=1)
    s0 = np.percentile(std, 5)
    z_obs = (obs - mean) / (std + s0)
    z_null = (nulls - mean) / (std + s0)

    thr = np.sort(z_obs)[::-1]                                     # duplicates KEPT
    fdr = np.array([(z_null >= t).sum(1).mean() / max((z_obs >= t).sum(), 1) for t in thr])
    q_mono = np.clip(np.minimum.accumulate(fdr[::-1])[::-1], 0, 1)
    q = q_mono[np.searchsorted(-thr, -z_obs, side="left")]

    assert np.allclose(got["z_l2"].values, z_obs, rtol=0, atol=1e-12)
    assert np.allclose(got["qval_l2_sam"].values, q, rtol=0, atol=1e-12)


def test_q_is_non_increasing_in_z():
    """Catches a flipped monotonization, which looks correct read in isolation."""
    rng = np.random.default_rng(1)
    spec = {f"P{i}": (float(rng.normal(2, 2)), list(rng.normal(0, 1, size=40)))
            for i in range(15)}
    df, _ = compute_sam_fdr(frame(spec))
    df = df.sort_values("z_l2", ascending=False)
    q = df["qval_l2_sam"].values
    assert np.all(np.diff(q) >= -1e-12), "q must not rise as z falls"
    assert q.min() >= 0.0 and q.max() <= 1.0


def test_partitions_are_calibrated_independently():
    """A perturbation's q must not depend on which OTHER partition levels are present.

    This keeps the calls of each partition level independent. Adding a cell type to the
    run must not move another cell type's q-values.
    """
    a = frame(GOLDEN, partition="A")
    b = frame({"Q1": (9, [1, 2, 3, 4, 9]), "Q2": (2, [1, 2, 3, 4, 5])}, partition="B")

    alone, _ = compute_sam_fdr(a)
    both, _ = compute_sam_fdr(pd.concat([a, b], ignore_index=True))
    both_a = both[both.cell_type == "A"]

    alone = alone.sort_values("perturbation").reset_index(drop=True)
    both_a = both_a.sort_values("perturbation").reset_index(drop=True)
    # bit-identical, not merely close
    assert np.array_equal(alone["qval_l2_sam"].values, both_a["qval_l2_sam"].values)
    assert np.array_equal(alone["z_l2"].values, both_a["z_l2"].values)


def test_a_nan_observation_is_dropped_from_the_threshold_set():
    """NaN gets q=NaN, and it leaves R(t) -- which changes everyone else's q.

    Pinning the knock-on effect is the point: it proves NaN is excluded rather than
    treated as -inf or quietly filled.
    """
    spec = dict(GOLDEN)
    spec["P2"] = (np.nan, [1, 2, 3, 4, 5])
    df, _ = compute_sam_fdr(frame(spec))
    df = df.set_index("perturbation")

    assert np.isnan(df.loc["P2", "qval_l2_sam"])
    # R(t) at the smallest threshold is now 3, not 4:  1.6/3 = 0.5333...
    assert np.allclose(df.loc["P3", "qval_l2_sam"], 1.6 / 3)
    assert np.allclose(df.loc["P4", "qval_l2_sam"], 1.6 / 3)


def test_the_partition_column_keeps_its_own_name():
    """`partition_col='tissue'` must produce a `tissue` column, not `cell_type`."""
    df, _ = compute_sam_fdr(frame(GOLDEN, partition_col="tissue"), partition_col="tissue")
    assert "tissue" in df.columns
    assert "cell_type" not in df.columns


def test_two_metrics_collapse_to_one_row_per_key():
    """The groupby(...).first() at the end is load-bearing for the top-N sweep."""
    df = frame(GOLDEN)
    df["l2_m50"] = df["l2"] * 2.0
    out, _ = compute_sam_fdr(df, metrics=("l2", "l2_m50"))

    assert len(out) == 4, "one row per (n_cells, cell_type, perturbation)"
    for m in ("l2", "l2_m50"):
        for pre, post in (("z_", ""), ("z_no_s0_", ""), ("null_mean_", ""),
                          ("null_std_", ""), ("qval_", "_sam")):
            assert f"{pre}{m}{post}" in out.columns, f"{pre}{m}{post} missing"


def test_output_column_names_are_the_downstream_contract():
    df, _ = compute_sam_fdr(frame(GOLDEN))
    for col in ("n_cells", "cell_type", "perturbation", "z_l2", "z_no_s0_l2",
                "null_mean_l2", "null_std_l2", "qval_l2_sam"):
        assert col in df.columns, col
