"""``exclude_genes``: drop LISTED genes from LISTED perturbations' candidate features.

The use case is a cis off-target: a CRISPRi guide that also silences a gene next to its target.
``exclude_target_gene`` cannot see that gene (it matches the label to one var_name), so the
neighbour's knockdown would stay in the distance. These tests pin four properties:

1. a listed gene is removed for the perturbation it is listed for, in EVERY replicate, and for no
   other perturbation (unlisted perturbations' replicate distances are bit-identical);
2. listing each perturbation's own gene reproduces ``exclude_target_gene`` exactly, and the two
   masks union when combined;
3. the same holds on the low-memory and the top-N-sweep paths;
4. the plumbing (TSV parsing, CLI flag, YAML key) reaches the driver, and a config written
   without the option is unchanged.
"""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml

import pertscan.cli as cli
import pertscan.driver as driver
from pertscan import PermTestConfig, load_config, run_permutation_test
from pertscan.exclusions import (add_listed_genes, normalize_exclude_genes,
                                 read_exclude_genes_tsv)

GENES = [f"g{i}" for i in range(30)]
KW = dict(partition_column="ct", perturbation_column="pert", control_condition="control",
          top_n_features=3, n_reps=25, n_jobs=1, already_normalized=True,
          min_cells_per_perturbation=10, min_cells_per_pert_per_ct=10, verbose=False)


def _screen(seed=0, n_cells=60):
    """control, g0, g1, g2 (all named after genes). g0 knocks down g0 AND a 'neighbour' g10;
    g1 knocks down g1 and moves g11; g2 moves g12 only. Every effect is large enough to be in
    the top 3 when it competes."""
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    for name, own, other in (("control", None, None), ("g0", 0, 10), ("g1", 1, 11),
                             ("g2", None, 12)):
        X = rng.normal(1.0, 0.3, size=(n_cells, len(GENES)))
        if own is not None:
            X[:, own] += 6.0
        if other is not None:
            X[:, other] += 4.0
        X[:, 20] += 0.0 if name == "control" else 0.9
        blocks.append(X)
        labels += [name] * n_cells
    obs = pd.DataFrame({"pert": labels, "ct": "one"}, index=[f"c{i}" for i in range(len(labels))])
    return ad.AnnData(np.vstack(blocks).astype(np.float32), obs=obs, var=pd.DataFrame(index=GENES))


def _tsv(tmp_path, rows, header=("perturbation", "gene"), name="excl.tsv"):
    p = tmp_path / name
    p.write_text("\t".join(header) + "\n" + "".join("\t".join(r) + "\n" for r in rows))
    return str(p)


def _master(res):
    return res.master_df.sort_values(["perturbation", "rep"]).reset_index(drop=True)


# ---------------------------------------------------------------- parsing ---------------------

def test_tsv_parsing_dedups_strips_and_ignores_extra_columns(tmp_path):
    p = _tsv(tmp_path, [("A", "X1", "note"), ("A", " X2 ", ""), ("A", "X1", "dup"), ("B", "NA", "")],
             header=("perturbation", "gene", "source"))
    got = read_exclude_genes_tsv(p)
    assert got == {(None, "A"): ("X1", "X2"), (None, "B"): ("NA",)}, \
        "NA must stay a gene NAME, duplicates collapse, whitespace is stripped, extra columns ignored"


def test_tsv_partition_column_restricts_rows(tmp_path):
    p = _tsv(tmp_path, [("A", "X1", "lvl1"), ("A", "X2", "")], header=("perturbation", "gene", "partition"))
    assert read_exclude_genes_tsv(p) == {("lvl1", "A"): ("X1",), (None, "A"): ("X2",)}


@pytest.mark.parametrize("header,rows,match", [
    (("perturbation", "genes"), [("A", "X")], "missing column"),
    (("perturbation", "gene"), [], "no rows"),
    (("perturbation", "gene"), [("A", "")], "empty perturbation or gene"),
])
def test_tsv_format_errors_are_fatal(tmp_path, header, rows, match):
    with pytest.raises(ValueError, match=match):
        read_exclude_genes_tsv(_tsv(tmp_path, rows, header=header))


def test_mapping_forms():
    assert normalize_exclude_genes({"A": "X", "B": ["Y", "Z", "Y"]}) == \
        {(None, "A"): ("X",), (None, "B"): ("Y", "Z")}
    assert normalize_exclude_genes({("lvl", "A"): ["X"], (None, "B"): "Y"}) == \
        {("lvl", "A"): ("X",), (None, "B"): ("Y",)}
    with pytest.raises(ValueError):
        normalize_exclude_genes({})
    with pytest.raises(TypeError):
        normalize_exclude_genes(["A", "X"])


# ---------------------------------------------------------------- the mask ---------------------

def test_add_listed_genes_unit():
    groups, ctrl, genes = ["control", "A", "B", "C"], 0, ["A", "B", "N1", "N2", "Z"]
    excl = normalize_exclude_genes({"A": ["N1", "N2"], "control": ["Z"], "D": ["Z"],
                                    ("other", "B"): ["N1"], "C": ["unknown"]})
    target = {1: np.array([0]), 2: np.array([1])}           # what exclude_target_gene builds
    got, rep = add_listed_genes(target, groups, ctrl, genes, excl, "one")
    assert set(got) == {1, 2}
    assert got[1].tolist() == [0, 2, 3], "A: own gene unioned with its two neighbours"
    assert got[2] is target[2], "B: its row is for another partition level -> untouched"
    assert 0 not in got, "the control group is never blocked"
    assert target[1].tolist() == [0], "the input mask is not modified"
    assert rep["extra_genes_blocked"] == 2 and rep["perturbations_with_extra_block"] == 1
    assert rep["listed_perturbations_absent"] == 2 and rep["examples_absent"] == ["D", "control"], \
        "a listed label that is not a tested perturbation here (absent, or the control) is reported"
    assert rep["listed_genes_not_in_var_names"] == 1 and rep["examples_unknown_genes"] == ["unknown"]
    got2, _ = add_listed_genes(None, groups, ctrl, genes, excl, "other")
    assert got2[2].tolist() == [2], "the partition-restricted row applies at its own level"
    # nothing matches -> the incoming mask comes back as it was (None stays None, {} stays {})
    none_excl = normalize_exclude_genes({"C": ["unknown"]})
    assert add_listed_genes(None, groups, ctrl, genes, none_excl, "one")[0] is None
    empty = {}
    assert add_listed_genes(empty, groups, ctrl, genes, none_excl, "one")[0] is empty


# ---------------------------------------------------------------- the driver ------------------

def _record_selection(monkeypatch):
    """Wrap both selectors so every replicate's selected gene indices can be inspected
    (n_jobs=1 runs the replicates in-process, so the patch is seen)."""
    seen = []
    for name in ("de_top_n_genes", "de_top_n_genes_sorted"):
        real = getattr(driver, name)

        def wrap(*a, _real=real, **k):
            out = _real(*a, **k)
            seen.append(out)
            return out
        monkeypatch.setattr(driver, name, wrap)
    return seen


@pytest.mark.parametrize("low_memory", [False, True])
def test_listed_gene_is_excluded_only_for_its_perturbation_in_every_replicate(
        tmp_path, monkeypatch, low_memory):
    A = _screen()
    tsv = _tsv(tmp_path, [("g0", "g10")])
    base = run_permutation_test(A, exclude_target_gene=True, low_memory=low_memory, **KW)
    seen = _record_selection(monkeypatch)
    on = run_permutation_test(A, exclude_target_gene=True, exclude_genes=tsv,
                              low_memory=low_memory, **KW)
    assert on.params["exclude_genes"] == tsv
    assert on.params["exclude_genes_report"][0]["extra_genes_blocked"] == 1

    # group codes are the sorted labels: control 0, g0 1, g1 2, g2 3
    assert len(seen) == KW["n_reps"]
    assert all(10 not in sel[1] for sel in seen), "g10 must never be selected for g0, in any replicate"
    assert all(0 not in sel[1] for sel in seen), "g0's own gene stays blocked (target mask unioned)"
    assert 11 in seen[0][2] and 12 in seen[0][3], "the other perturbations keep their strong genes"

    mb, mo = _master(base), _master(on)
    for p in ("g1", "g2"):
        pd.testing.assert_frame_equal(mb[mb.perturbation == p].reset_index(drop=True),
                                      mo[mo.perturbation == p].reset_index(drop=True),
                                      check_exact=True)
    d_b = mb[(mb.perturbation == "g0") & (mb.rep == 1)].l2.item()
    d_o = mo[(mo.perturbation == "g0") & (mo.rep == 1)].l2.item()
    assert d_o < d_b, "removing g0's neighbour must shrink its observed distance"


@pytest.mark.parametrize("low_memory,top_n", [(False, 3), (True, 3), (False, [2, 3])])
def test_listing_own_genes_reproduces_exclude_target_gene_exactly(low_memory, top_n):
    A = _screen()
    kw = dict(KW, top_n_features=top_n, low_memory=low_memory)
    ref = run_permutation_test(A, exclude_target_gene=True, **kw)
    own = run_permutation_test(A, exclude_genes={"g0": "g0", "g1": "g1", "g2": "g2"}, **kw)
    pd.testing.assert_frame_equal(_master(ref), _master(own), check_exact=True)
    pd.testing.assert_frame_equal(ref.sam_fdr_df, own.sam_fdr_df, check_exact=True)


def test_target_mask_and_list_union_equals_one_explicit_list():
    A = _screen()
    combined = run_permutation_test(A, exclude_target_gene=True, exclude_genes={"g0": "g10"}, **KW)
    explicit = run_permutation_test(A, exclude_genes={"g0": ["g0", "g10"], "g1": "g1", "g2": "g2"}, **KW)
    pd.testing.assert_frame_equal(_master(combined), _master(explicit), check_exact=True)
    pd.testing.assert_frame_equal(combined.sam_fdr_df, explicit.sam_fdr_df, check_exact=True)


def test_a_list_in_the_wrong_namespace_is_refused():
    with pytest.raises(ValueError, match="none of its 2 genes is a var_name"):
        run_permutation_test(_screen(), exclude_genes={"g0": ["ENSG01", "ENSG02"]}, **KW)


def test_default_is_off_and_recorded():
    res = run_permutation_test(_screen(), **KW)
    assert res.params["exclude_genes"] is None and res.params["exclude_genes_report"] is None


# ---------------------------------------------------------------- plumbing --------------------

@pytest.fixture
def captured(monkeypatch):
    seen = {}

    def fake_run(h5ad, **kw):
        seen.update(kw)
        raise SystemExit(0)
    monkeypatch.setattr("pertscan.driver.run_permutation_test", fake_run)
    return seen


def _cli(argv):
    try:
        cli.main(argv)
    except SystemExit:
        pass


def test_cli_flag_reaches_the_driver_flags_only(captured):
    _cli(["run", "--h5ad", "x.h5ad", "--cell-type-column", "ct", "--perturbation-column", "p",
          "--control", "c", "--exclude-genes-tsv", "n.tsv"])
    assert captured["exclude_genes"] == "n.tsv"
    captured.clear()
    _cli(["run", "--h5ad", "x.h5ad", "--cell-type-column", "ct", "--perturbation-column", "p",
          "--control", "c"])
    assert captured["exclude_genes"] is None, "off unless asked for"


def test_cli_flag_overrides_and_yaml_key_is_read(tmp_path, captured):
    cfg = {"data": {"h5ad": "d.h5ad"}, "columns": {"cell_type": "ct", "perturbation": "p", "control": "c"},
           "params": {"exclude_genes_tsv": "from_yaml.tsv"}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    _cli(["run", "--config", str(p)])
    assert captured["exclude_genes"] == "from_yaml.tsv"
    captured.clear()
    _cli(["run", "--config", str(p), "--exclude-genes-tsv", "flag.tsv"])
    assert captured["exclude_genes"] == "flag.tsv"
    del cfg["params"]["exclude_genes_tsv"]
    p.write_text(yaml.safe_dump(cfg))
    captured.clear()
    _cli(["run", "--config", str(p)])
    assert captured["exclude_genes"] is None


def test_saved_config_without_the_option_has_no_new_key(tmp_path):
    c = PermTestConfig(h5ad="d.h5ad", cell_type_column="ct", perturbation_column="p", control_condition="c")
    assert "exclude_genes_tsv" not in c.to_yaml_dict()["params"]
    c.exclude_genes_tsv = "n.tsv"
    c.save(tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").exclude_genes_tsv == "n.tsv"


def test_cli_end_to_end_writes_outputs(tmp_path):
    h5 = tmp_path / "s.h5ad"
    _screen().write_h5ad(h5)
    tsv = _tsv(tmp_path, [("g0", "g10")])
    common = ["run", "--h5ad", str(h5), "--cell-type-column", "ct", "--perturbation-column", "pert",
              "--control", "control", "--top-n", "3", "--n-reps", "20", "--n-jobs", "1",
              "--min-cells-per-pert", "10", "--min-cells-per-pert-per-ct", "10",
              "--already-normalized", "--exclude-target-gene", "--write-master"]
    cli.main(common + ["--stats-dir", str(tmp_path / "s0"), "--significance-dir", str(tmp_path / "q0")])
    cli.main(common + ["--exclude-genes-tsv", tsv,
                       "--stats-dir", str(tmp_path / "s1"), "--significance-dir", str(tmp_path / "q1")])
    q0 = pd.read_csv(tmp_path / "q0" / "pval_df_one.tsv", sep="\t").set_index("perturbation")
    q1 = pd.read_csv(tmp_path / "q1" / "pval_df_one.tsv", sep="\t").set_index("perturbation")
    assert list(q0.columns) == list(q1.columns) and list(q0.index) == list(q1.index)
    m0 = pd.read_parquet(tmp_path / "s0" / "master_df.parquet") if (tmp_path / "s0" / "master_df.parquet").exists() \
        else pd.read_csv(tmp_path / "s0" / "master_df.tsv.gz", sep="\t")
    m1 = pd.read_parquet(tmp_path / "s1" / "master_df.parquet") if (tmp_path / "s1" / "master_df.parquet").exists() \
        else pd.read_csv(tmp_path / "s1" / "master_df.tsv.gz", sep="\t")
    k = ["perturbation", "rep"]
    m0, m1 = m0.sort_values(k).reset_index(drop=True), m1.sort_values(k).reset_index(drop=True)
    unl = m0.perturbation != "g0"
    pd.testing.assert_frame_equal(m0[unl].reset_index(drop=True), m1[unl].reset_index(drop=True), check_exact=True)
    assert (m1[~unl].l2.values != m0[~unl].l2.values).any()
