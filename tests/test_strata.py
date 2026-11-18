"""Restricted permutation: does stratifying actually remove a covariate-driven call?

The fixture builds the failure mode the option exists for. One perturbation's cells all
come from a single mouse, and that mouse carries an expression shift. Unstratified, the
null draws cells from every mouse, never reproduces the shift, and calls the perturbation.
Stratified by mouse, the null keeps the label inside that mouse, so the shift appears in
both arms and cancels.

If these ever start failing in the same direction, the restriction has stopped restricting.
"""
import numpy as np
import pandas as pd
import pytest
import anndata as ad

from pertscan import run_permutation_test, assess_strata

N_MICE, N_PERT, N_PER_PERT, N_CTRL, N_GENES = 6, 12, 60, 300, 200
CONFOUNDED = "P00"
AFFECTED_GENES = slice(0, 25)
MOUSE_SHIFT = 1.5


def _build(seed=0, confound=True):
    """One perturbation pinned to mouse0, which carries a shift on a block of genes."""
    rng = np.random.default_rng(seed)
    pert, mouse = [], []
    for i in range(N_PERT):
        name = f"P{i:02d}"
        if confound and name == CONFOUNDED:
            m = ["mouse0"] * N_PER_PERT                      # entirely inside one mouse
        else:
            m = [f"mouse{j % N_MICE}" for j in range(N_PER_PERT)]
        pert += [name] * N_PER_PERT
        mouse += m
    pert += ["NT"] * N_CTRL
    mouse += [f"mouse{j % N_MICE}" for j in range(N_CTRL)]

    # a guide id: nested inside `pert` by construction, so NOT a usable stratum
    guide = [f"{p}_{i % 4}" for i, p in enumerate(pert)]
    obs = pd.DataFrame({"ct": "CT1", "pert": pert, "mouse": mouse, "guide": guide})
    obs.index = obs.index.astype(str)
    X = rng.gamma(1.5, 1.0, size=(len(obs), N_GENES)).astype(np.float32)
    X[(obs.mouse == "mouse0").values, AFFECTED_GENES] += MOUSE_SHIFT   # the confounder
    return ad.AnnData(X=X, obs=obs)


def _run(adata, strata_column, n_reps=200, seed=0):
    res = run_permutation_test(
        adata, cell_type_column="ct", perturbation_column="pert", control_condition="NT",
        top_n_features=20, gene_s0_percentile=5, s0_percentile=5, n_reps=n_reps,
        n_jobs=2, min_cells_per_perturbation=40, min_cells_per_pert_per_ct=40,
        already_normalized=True, strata_column=strata_column, verbose=False)
    return res.sam_fdr_df.set_index("perturbation")["qval_l2_sam"]


def test_unstratified_calls_the_confounded_perturbation():
    q = _run(_build(), strata_column=None)
    assert q[CONFOUNDED] < 0.05, (
        "the fixture is supposed to produce a covariate-driven false positive; if this "
        "fails the confound is too weak to test anything")


def test_stratifying_removes_it():
    q = _run(_build(), strata_column="mouse")
    assert q[CONFOUNDED] >= 0.05, (
        f"stratifying by mouse should absorb the mouse effect, but q={q[CONFOUNDED]:.4f}")


def test_stratifying_does_not_gut_an_unconfounded_screen():
    """Guard against the restriction simply killing all signal."""
    q = _run(_build(confound=False), strata_column="mouse")
    assert (q < 0.05).sum() <= 1, "restricted permutation is calling unconfounded labels"


def test_assess_strata_flags_the_confound():
    rep = assess_strata(_build(), cell_type_column="ct", perturbation_column="pert",
                        control_condition="NT", strata_column="mouse",
                        n_perm=199, verbose=False)
    p = rep.per_perturbation.set_index("perturbation")
    assert p.loc[CONFOUNDED, "z"] > p["z"].drop(CONFOUNDED).max(), \
        "the pinned perturbation should be the most concentrated one"
    assert p.loc[CONFOUNDED, "eff_strata"] == pytest.approx(1.0, abs=0.01), \
        "it sits in exactly one stratum"
    assert p.loc[CONFOUNDED, "n_strata_present"] == 1


def test_immovable_perturbation_is_reported_and_does_not_crash():
    """A stratum holding only one label pins it — report it, still run."""
    a = _build()
    # give the confounded perturbation a private mouse: nothing else to swap with
    a.obs.loc[(a.obs.pert == CONFOUNDED).values, "mouse"] = "mouse_private"
    rep = assess_strata(a, cell_type_column="ct", perturbation_column="pert",
                        control_condition="NT", strata_column="mouse",
                        n_perm=99, verbose=False)
    p = rep.per_perturbation.set_index("perturbation")
    assert bool(p.loc[CONFOUNDED, "immovable"]), "a private stratum makes the label immovable"
    assert any("IMMOVABLE" in w for w in rep.warnings)

    q = _run(a, strata_column="mouse", n_reps=100)          # must not raise
    assert CONFOUNDED in q.index


def test_strata_permutation_preserves_per_stratum_composition():
    """The property the whole thing rests on."""
    from pertscan.permute import shuffle_pert_labels_within_ct
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 5, size=500)
    strata = rng.integers(0, 7, size=500)
    out = shuffle_pert_labels_within_ct(codes, seed=3, ctrl_code=0, strata=strata)
    for s in np.unique(strata):
        m = strata == s
        assert sorted(codes[m]) == sorted(out[m]), "labels leaked across strata"
    assert not np.array_equal(codes, out), "nothing was permuted at all"


def test_nested_column_is_named_as_such_not_reported_as_confounded():
    """A guide id is part of the perturbation, not a covariate.

    Its symptoms (every label maximally concentrated, nothing movable) otherwise read as
    "hugely confounded, definitely stratify" — the exact opposite of the right advice.
    """
    a = _build()
    rep = assess_strata(a, cell_type_column="ct", perturbation_column="pert",
                        control_condition="NT", strata_column="guide",  # nested in `pert`
                        n_perm=99, verbose=False)
    joined = " ".join(rep.warnings)
    assert "NESTED" in joined, "a nested column must be named as nested"
    assert "stratifying is likely worth it" not in joined, \
        "must not advise stratifying on a column that makes every label immovable"
    assert bool(rep.per_perturbation["nested_column"].all())


def test_partition_column_is_the_primary_name_and_the_alias_still_works():
    """Cell type is the usual partition, not a requirement — the API should say so."""
    from pertscan.config import resolve_partition_column
    assert resolve_partition_column(partition_column="tissue") == "tissue"
    assert resolve_partition_column(cell_type_column="ct") == "ct"
    with pytest.raises(TypeError):
        resolve_partition_column()                       # neither
    with pytest.raises(TypeError):
        resolve_partition_column("a", "b")               # both

    a = _build(confound=False)
    a.obs["tissue"] = a.obs["ct"]                        # same grouping, different name
    q1 = _run(a, strata_column=None)
    res = run_permutation_test(
        a, partition_column="tissue", perturbation_column="pert", control_condition="NT",
        top_n_features=20, gene_s0_percentile=5, s0_percentile=5, n_reps=200, n_jobs=2,
        min_cells_per_perturbation=40, min_cells_per_pert_per_ct=40,
        already_normalized=True, verbose=False)
    q2 = res.sam_fdr_df.set_index("perturbation")["qval_l2_sam"]
    assert np.allclose(q1.sort_index().values, q2.sort_index().values), \
        "partitioning by an identically-valued column must give identical results"
    assert "tissue" in res.sam_fdr_df.columns and "cell_type" not in res.sam_fdr_df.columns, \
        "outputs must carry the partition column under its OWN name"
    from pertscan import detect_partition_column
    assert detect_partition_column(res.sam_fdr_df) == "tissue"
    assert detect_partition_column(res.master_df) == "tissue"
    assert res.partition_column == "tissue"


def test_detect_partition_column_finds_cell_type_or_a_custom_name(tmp_path):
    """A reader must accept files that call the partition column `cell_type` and files that
    carry it under its own name."""
    from pertscan import detect_partition_column
    fixed = dict(n_cells="full_data", perturbation=["P00"], qval_l2_sam=[0.01],
                 z_l2=[4.0], null_mean_l2=[0.9], null_std_l2=[0.04])
    plain = pd.DataFrame({**fixed, "cell_type": ["CT1"]})
    custom = pd.DataFrame({**fixed, "predicted_group": ["CT1"]})
    assert detect_partition_column(plain) == "cell_type"
    assert detect_partition_column(custom) == "predicted_group"
    with pytest.raises(ValueError):
        detect_partition_column(pd.DataFrame({**fixed, "a": ["x"], "b": ["y"]}))


def test_written_files_carry_the_partition_column_name(tmp_path):
    a = _build(confound=False)
    a.obs["tissue"] = a.obs["ct"]
    res = run_permutation_test(
        a, partition_column="tissue", perturbation_column="pert", control_condition="NT",
        top_n_features=20, gene_s0_percentile=5, s0_percentile=5, n_reps=60, n_jobs=2,
        min_cells_per_perturbation=40, min_cells_per_pert_per_ct=40,
        already_normalized=True, verbose=False)
    res.write(str(tmp_path / "stats"), str(tmp_path / "sig"), write_master=True)
    for f in ("stats/sam_fdr_df.tsv", "stats/cell_counts.tsv"):
        cols = pd.read_csv(tmp_path / f, sep="\t", nrows=0).columns
        assert "tissue" in cols and "cell_type" not in cols, f


# ---------------------------------------------------------------------------------------
# Several blocking columns. The blocks are the COMBINATION of the levels, so a
# perturbation's composition is pinned in every (col1, col2) cell -- which pins each
# column's marginal too. These guard the interface and the property it has to deliver.
# ---------------------------------------------------------------------------------------

def _build_two_factor(seed=0):
    """`mouse` and `batch` cross each other; one perturbation is pinned to batchB."""
    rng = np.random.default_rng(seed)
    pert, mouse, batch = [], [], []
    # mouse and batch must be CROSSED, not aliased: j % N_MICE and j % 2 share a period
    # when N_MICE is even, which would nest batch inside mouse and collapse the blocks.
    for i in range(N_PERT):
        name = f"P{i:02d}"
        for j in range(N_PER_PERT):
            pert.append(name)
            mouse.append(f"mouse{j % N_MICE}")
            batch.append("batchB" if name == CONFOUNDED else f"batch{'AB'[(j // N_MICE) % 2]}")
    for j in range(N_CTRL):
        pert.append("NT"); mouse.append(f"mouse{j % N_MICE}")
        batch.append(f"batch{'AB'[(j // N_MICE) % 2]}")
    obs = pd.DataFrame({"ct": "CT1", "pert": pert, "mouse": mouse, "batch": batch})
    obs.index = obs.index.astype(str)
    X = rng.gamma(1.5, 1.0, size=(len(obs), N_GENES)).astype(np.float32)
    X[(obs.batch == "batchB").values, AFFECTED_GENES] += MOUSE_SHIFT   # batch-driven shift
    return ad.AnnData(X=X, obs=obs)


def test_build_combines_columns_into_one_block_per_combination():
    from pertscan import strata as st
    obs = pd.DataFrame({"a": ["x", "x", "y", "y"], "b": ["1", "2", "1", "2"]})
    blocks = st.build(obs, ["a", "b"])
    assert len(set(blocks)) == 4, "each (a, b) combination must be its own block"
    assert st.build(obs, "a").tolist() == ["x", "x", "y", "y"]
    assert st.build(obs, None) is None
    assert st.label(["a", "b"]) == "a x b" and st.label("a") == "a"


def test_build_does_not_collide_when_values_contain_a_separator():
    """('a_b', 'c') and ('a', 'b_c') must not land in the same block."""
    from pertscan import strata as st
    obs = pd.DataFrame({"a": ["a_b", "a"], "b": ["c", "b_c"]})
    assert len(set(st.build(obs, ["a", "b"]))) == 2


def test_two_column_permutation_preserves_both_marginals():
    from pertscan import strata as st
    from pertscan.permute import shuffle_pert_labels_within_ct
    adata = _build_two_factor()
    obs = adata.obs
    codes, uniq = pd.factorize(obs["pert"].values)
    blocks = st.build(obs, ["mouse", "batch"])
    out = shuffle_pert_labels_within_ct(codes, seed=1, ctrl_code=int(np.where(uniq == "NT")[0][0]),
                                        strata=blocks)
    for col in ("mouse", "batch"):
        before = pd.crosstab(obs["pert"].values, obs[col].values)
        after = pd.crosstab(uniq[out], obs[col].values)
        pd.testing.assert_frame_equal(before, after.loc[before.index, before.columns])
    joint_before = pd.crosstab(obs["pert"].values, blocks)
    joint_after = pd.crosstab(uniq[out], blocks)
    pd.testing.assert_frame_equal(
        joint_before, joint_after.loc[joint_before.index, joint_before.columns])


def test_two_dimensional_strata_is_rejected_not_silently_mangled():
    """A raw two-column array would reach np.argsort and sort along the wrong axis."""
    from pertscan.permute import shuffle_pert_labels_within_ct
    codes = np.arange(10) % 3
    bad = np.stack([codes, codes], axis=1)
    with pytest.raises(ValueError, match="1-D"):
        shuffle_pert_labels_within_ct(codes, seed=0, ctrl_code=0, strata=bad)


def _z(adata, strata_column, n_reps=200):
    res = run_permutation_test(
        adata, cell_type_column="ct", perturbation_column="pert", control_condition="NT",
        top_n_features=20, n_reps=n_reps, n_jobs=2, min_cells_per_perturbation=40,
        min_cells_per_pert_per_ct=40, already_normalized=True,
        strata_column=strata_column, verbose=False)
    return res.sam_fdr_df.set_index("perturbation")["z_l2"]


def test_blocking_on_both_columns_removes_a_batch_driven_call():
    """The confounded perturbation must stop standing out once batch is blocked.

    Asserted on z rather than q: this fixture has 12 perturbations, so the pooled null is
    far too coarse for the q-value to resolve a z of 1.5 from one of 1.8, and an absolute
    q threshold would test the fixture's size rather than the restriction.
    """
    adata = _build_two_factor()
    z0 = _z(adata, None)
    assert z0[CONFOUNDED] > 3 * z0.drop(CONFOUNDED).max(), "fixture must be confounded"
    z1 = _z(adata, ["mouse", "batch"])
    assert z1[CONFOUNDED] <= z1.drop(CONFOUNDED).max(), (
        "after blocking on mouse x batch the confounded perturbation should sit inside "
        f"the spread of the unaffected ones (got {z1[CONFOUNDED]:.2f} vs max "
        f"{z1.drop(CONFOUNDED).max():.2f})")


def test_blocking_on_the_wrong_column_alone_does_not_help():
    """Guards that the combination is doing real work, not just any restriction."""
    adata = _build_two_factor()
    z_mouse = _z(adata, "mouse")          # the confounder here is batch, not mouse
    assert z_mouse[CONFOUNDED] > 3 * z_mouse.drop(CONFOUNDED).max(), (
        "blocking on mouse alone cannot absorb a batch-driven shift")
    z_both = _z(adata, ["mouse", "batch"])
    assert z_both[CONFOUNDED] < z_mouse[CONFOUNDED] / 3


def test_assess_strata_accepts_several_columns():
    rep = assess_strata(_build_two_factor(), cell_type_column="ct",
                        perturbation_column="pert", control_condition="NT",
                        strata_column=["mouse", "batch"], n_perm=99, n_reps=200,
                        verbose=False)
    assert rep.params["strata_column"] == ["mouse", "batch"]
    assert "mouse x batch" in rep.summary()


def test_missing_blocking_column_names_itself():
    from pertscan import strata as st
    obs = pd.DataFrame({"a": ["x"]})
    with pytest.raises(KeyError, match="nope"):
        st.build(obs, ["a", "nope"])


def test_low_memory_backed_path_honours_the_blocking_column(tmp_path):
    """The backed loader must receive the blocking column; without it low_memory=True would
    silently permute without restriction."""
    from pertscan.io import extract_normalized_counts
    p = tmp_path / "two_factor.h5ad"
    _build_two_factor().write_h5ad(p)
    _, _, _, _, strata = extract_normalized_counts(
        str(p), cell_type_column="ct", perturbation_column="pert", control_condition="NT",
        already_normalized=True, keep_sparse=True,          # the low_memory/backed route
        strata_column=["mouse", "batch"], verbose=False)
    assert strata is not None, "blocking column was dropped on the low_memory path"
    assert len(set(strata)) == N_MICE * 2, "expected one block per (mouse, batch)"
