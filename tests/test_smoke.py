"""Fast smoke test on a tiny synthetic dataset (runs in seconds, no cluster)."""
import anndata as ad
import numpy as np
import pandas as pd

import scipy.sparse as sp

from pertscan import run_permutation_test
from pertscan.stats import grouped_mean_std_fast, grouped_mean_std_streaming


def _make_adata(seed=0, n_genes=60):
    rng = np.random.default_rng(seed)
    Xs, cts, perts = [], [], []

    def add(n, label, shift_genes=None, shift=0.0):
        X = rng.normal(1.0, 1.0, size=(n, n_genes))
        if shift_genes is not None:
            X[:, shift_genes] += shift
        Xs.append(X)
        cts.extend(["ctA"] * n)
        perts.extend([label] * n)

    add(300, "control")
    add(60, "real", shift_genes=np.arange(10), shift=3.0)   # planted strong effect
    for j in range(1, 5):
        add(60, f"null{j}")
    X = np.vstack(Xs).astype(np.float32)
    obs = pd.DataFrame({"cell_type": cts, "perturbation": perts})
    a = ad.AnnData(X=X, obs=obs)
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    return a


def test_grouped_mean_std_matches_pandas():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 10))
    codes = rng.integers(0, 4, size=200)
    mean, std, counts = grouped_mean_std_fast(X, X * X, codes, 4)
    df = pd.DataFrame(X)
    df["g"] = codes
    assert np.allclose(mean, df.groupby("g").mean().values, atol=1e-5)
    assert np.allclose(std, df.groupby("g").std(ddof=1).values, atol=1e-5)
    assert list(counts) == list(df.groupby("g").size().values)


def test_grouped_mean_std_streaming_matches_fast():
    """The low-memory streaming moments must equal the fast (materialized-X2) path,
    for both dense and sparse X, across several block boundaries."""
    rng = np.random.default_rng(2)
    X = (rng.uniform(0, 5, size=(500, 30)).astype(np.float32)
         * (rng.random((500, 30)) < 0.5))          # ~50% dense, like real log-norm data
    codes = rng.integers(0, 6, size=500)
    m1, s1, c1 = grouped_mean_std_fast(X, X * X, codes, 6)
    for Xin in (X, sp.csr_matrix(X)):               # dense and sparse both stream correctly
        m2, s2, c2 = grouped_mean_std_streaming(Xin, codes, 6, block_size=64)
        assert np.allclose(m1, m2, atol=1e-6, equal_nan=True)
        assert np.allclose(s1, s2, atol=1e-6, equal_nan=True)
        assert list(c1) == list(c2)


def test_low_memory_equals_fast():
    """End-to-end: low_memory mode reproduces the default path's SAM output (same seeds)."""
    a = _make_adata()
    a.X = sp.csr_matrix(a.X)                         # exercise the sparse streaming branch
    kw = dict(cell_type_column="cell_type", perturbation_column="perturbation",
              control_condition="control", cell_types=["ctA"], top_n_features=15,
              n_reps=50, n_jobs=1, min_cells_per_perturbation=10,
              min_cells_per_pert_per_ct=10, already_normalized=True, verbose=False)
    fast = run_permutation_test(a.copy(), low_memory=False, **kw).sam_fdr_df
    lowm = run_permutation_test(a.copy(), low_memory=True, block_size=128, **kw).sam_fdr_df
    f = fast.set_index("perturbation").sort_index()
    g = lowm.set_index("perturbation").sort_index()
    assert list(f.index) == list(g.index)
    for col in ["z_l2", "null_mean_l2", "null_std_l2", "qval_l2_sam"]:
        assert np.allclose(f[col].values, g[col].values, atol=1e-6, equal_nan=True)


def test_low_memory_backed_path_matches_fast(tmp_path):
    """low_memory reading from an h5ad *path* (backed, materialize kept rows) matches fast."""
    a = _make_adata()
    a.X = sp.csr_matrix(a.X)
    p = tmp_path / "tiny.h5ad"
    a.write_h5ad(p)
    kw = dict(cell_type_column="cell_type", perturbation_column="perturbation",
              control_condition="control", cell_types=["ctA"], top_n_features=15,
              n_reps=50, n_jobs=1, min_cells_per_perturbation=10,
              min_cells_per_pert_per_ct=10, already_normalized=True, verbose=False)
    fast = run_permutation_test(a.copy(), low_memory=False, **kw).sam_fdr_df
    back = run_permutation_test(str(p), low_memory=True, block_size=128, **kw).sam_fdr_df
    f = fast.set_index("perturbation").sort_index()
    b = back.set_index("perturbation").sort_index()
    assert list(f.index) == list(b.index)
    for col in ["z_l2", "null_mean_l2", "null_std_l2", "qval_l2_sam"]:
        assert np.allclose(f[col].values, b[col].values, atol=1e-6, equal_nan=True)


def test_smoke_run(tmp_path):
    a = _make_adata()
    res = run_permutation_test(
        a, cell_type_column="cell_type", perturbation_column="perturbation",
        control_condition="control", cell_types=["ctA"], top_n_features=15,
        n_reps=50, n_jobs=1, min_cells_per_perturbation=10, min_cells_per_pert_per_ct=10,
        already_normalized=True, verbose=False,
    )
    df = res.sam_fdr_df
    expected = ["n_cells", "cell_type", "perturbation", "z_l2", "z_no_s0_l2",
                "null_mean_l2", "null_std_l2", "qval_l2_sam"]
    assert list(df.columns) == expected or set(expected).issubset(df.columns)
    assert df["qval_l2_sam"].notna().all()
    assert ((df["qval_l2_sam"] >= 0) & (df["qval_l2_sam"] <= 1)).all()
    assert (df["n_cells"] == "full_data").all()

    z = df.set_index("perturbation")["z_l2"]
    q = df.set_index("perturbation")["qval_l2_sam"]
    assert z.idxmax() == "real"                        # planted effect is most separated
    assert q["real"] <= q.drop("real").min()           # ... and most significant

    written = res.write(str(tmp_path / "stats"), str(tmp_path / "sig"))
    assert any("sam_fdr_df.tsv" in w for w in written)
    reloaded = pd.read_csv(tmp_path / "sig" / "pval_df_ctA.tsv", sep="\t")
    assert {"n_cells", "cell_type", "perturbation", "qval_l2_sam"}.issubset(reloaded.columns)


# --------------------------------------------------------------------------------------
# top-N sweep: one replicate evaluates every N from a single score-sorted selection.
# --------------------------------------------------------------------------------------

_SWEEP_KW = dict(cell_type_column="cell_type", perturbation_column="perturbation",
                 control_condition="control", n_reps=50, n_jobs=1,
                 min_cells_per_perturbation=10, min_cells_per_pert_per_ct=10,
                 already_normalized=True, verbose=False)


def test_scalar_top_n_keeps_the_single_metric_schema():
    """A bare int must not silently switch a caller onto the sweep's `l2_m<n>` naming."""
    res = run_permutation_test(_make_adata(), top_n_features=15, **_SWEEP_KW)
    assert "l2" in res.master_df.columns
    assert not [c for c in res.master_df.columns if c.startswith("l2_m")]
    assert "qval_l2_sam" in res.sam_fdr_df.columns
    assert res.params["top_n_features"] == 15


def test_sorted_selection_matches_the_unsorted_one():
    """`de_top_n_genes_sorted` must pick the same gene SET, only ordered."""
    from pertscan.features import de_top_n_genes, de_top_n_genes_sorted
    a = _make_adata()
    X = np.asarray(a.X, dtype=np.float64)
    codes = pd.Categorical(a.obs["perturbation"]).codes.astype(np.int64)
    ctrl = list(pd.Categorical(a.obs["perturbation"]).categories).index("control")
    mean, std, counts = grouped_mean_std_fast(X, X * X, codes, codes.max() + 1)
    plain = de_top_n_genes(mean, std, counts, ctrl, 15)
    srt = de_top_n_genes_sorted(mean, std, counts, ctrl, 15)
    assert set(plain) == set(srt)
    for k in plain:
        assert set(plain[k].tolist()) == set(srt[k].tolist())


def test_sweep_matches_separate_single_n_runs():
    ns = [15, 30, 60]
    sweep = run_permutation_test(_make_adata(), top_n_features=ns, **_SWEEP_KW)
    for n in ns:
        single = run_permutation_test(_make_adata(), top_n_features=n, **_SWEEP_KW)
        a = sweep.sam_fdr_df.set_index("perturbation")
        b = single.sam_fdr_df.set_index("perturbation")
        # cumsum vs np.linalg.norm reduce in a different order -> last-ulp, not bitwise
        assert np.allclose(a[f"z_l2_m{n}"].values, b["z_l2"].values, rtol=1e-10, atol=1e-10)
        assert np.allclose(a[f"qval_l2_m{n}_sam"].values, b["qval_l2_sam"].values,
                           rtol=1e-12, atol=1e-12)


def test_sweep_distances_are_nested_prefixes():
    """L2 over the top-n genes must be non-decreasing in n -- the selections are nested."""
    ns = [15, 30, 60]
    res = run_permutation_test(_make_adata(), top_n_features=ns, **_SWEEP_KW)
    vals = res.master_df[[f"l2_m{n}" for n in ns]].values
    assert np.all(np.diff(vals, axis=1) >= -1e-12)


def test_detect_partition_column_survives_the_sweep(tmp_path):
    """Multi-metric frames must not confuse the partition-column sniffer, and every metric
    must get its own significance file."""
    from pertscan import detect_partition_column
    ns = [15, 30]
    res = run_permutation_test(_make_adata(), top_n_features=ns, **_SWEEP_KW)
    assert detect_partition_column(res.master_df) == "cell_type"
    assert detect_partition_column(res.sam_fdr_df) == "cell_type"
    res.write(str(tmp_path / "stats"), str(tmp_path / "sig"))
    for n in ns:
        f = tmp_path / "sig" / f"pval_df_ctA__l2_m{n}.tsv"
        assert f.exists(), f"missing {f}"
        assert f"qval_l2_m{n}_sam" in pd.read_csv(f, sep="\t").columns


def test_cli_collapses_a_single_top_n_to_a_scalar(monkeypatch):
    """`--top-n 50` must keep the single-metric `l2` output; only 2+ values sweep.

    Absent, --top-n parses as None: on the `run` subparser every overridable flag
    defaults to None so cmd_run can tell "not given" from "given" (the real default,
    100, is applied in the flags-only branch). See test_flags_only_defaults_are_applied.
    """
    import pertscan.cli as cli
    captured = {}
    ap_args = ["run", "--h5ad", "x.h5ad", "--partition-column", "ct",
               "--perturbation-column", "p", "--control", "c"]
    monkeypatch.setattr(cli, "cmd_run", lambda a: captured.update(top_n=a.top_n_features))
    for flag, expect in (([], None), (["--top-n", "50"], 50), (["--top-n", "50", "100"],
                                                               [50, 100])):
        try:
            cli.main(ap_args + flag)
        except SystemExit:
            pass
        assert captured["top_n"] == expect, f"{flag} -> {captured['top_n']}"


# --------------------------------------------------------------- gene_s0_percentile sweep
def test_s0_sweep_emits_one_metric_per_s0_x_topn():
    """A sequence of s0 values crosses with the N sweep: len(s0) x len(N) paired metrics."""
    res = run_permutation_test(_make_adata(), top_n_features=[15, 30],
                               gene_s0_percentile=[1, 5, 25], **_SWEEP_KW)
    got = {c for c in res.sam_fdr_df.columns if c.startswith("qval_") and c.endswith("_sam")}
    want = {f"qval_l2_s{p:g}_m{n}_sam" for p in (1, 5, 25) for n in (15, 30)}
    assert got == want, f"got {sorted(got)}"


def test_scalar_s0_keeps_the_unprefixed_names():
    """A scalar gene_s0_percentile must keep the unprefixed metric names (l2_m<n>, no s<p>),
    so the output schema does not depend on whether s0 was given as a number."""
    res = run_permutation_test(_make_adata(), top_n_features=[15, 30],
                               gene_s0_percentile=5, **_SWEEP_KW)
    got = {c for c in res.sam_fdr_df.columns if c.startswith("qval_") and c.endswith("_sam")}
    assert got == {"qval_l2_m15_sam", "qval_l2_m30_sam"}, f"got {sorted(got)}"


def test_s0_sweep_reproduces_the_scalar_run_at_the_matching_s0():
    """The swept path must give the SAME distance at s0=p as a scalar run at s0=p -- the
    sweep moves where the loop sits, it does not change the statistic."""
    a = run_permutation_test(_make_adata(), top_n_features=[15, 30],
                             gene_s0_percentile=5, **_SWEEP_KW)
    b = run_permutation_test(_make_adata(), top_n_features=[15, 30],
                             gene_s0_percentile=[1, 5], **_SWEEP_KW)
    ka = a.master_df.sort_values(["perturbation", "rep"]).l2_m30.to_numpy()
    kb = b.master_df.sort_values(["perturbation", "rep"]).l2_s5_m30.to_numpy()
    np.testing.assert_allclose(ka, kb, rtol=0, atol=0)


def test_s0_sweep_distances_stay_nested_prefixes_within_each_s0():
    res = run_permutation_test(_make_adata(), top_n_features=[15, 30, 60],
                               gene_s0_percentile=[1, 25], **_SWEEP_KW)
    for p in (1, 25):
        vals = res.master_df[[f"l2_s{p:g}_m{n}" for n in (15, 30, 60)]].values
        assert np.all(np.diff(vals, axis=1) >= -1e-12)


def test_s0_sweep_rejects_out_of_range():
    import pytest
    from pertscan.driver import _as_s0_list
    with pytest.raises(ValueError):
        _as_s0_list([1, 5, 150])
    with pytest.raises(ValueError):
        _as_s0_list([])
