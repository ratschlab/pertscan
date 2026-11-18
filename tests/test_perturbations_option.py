"""``perturbations``: test a listed subset of perturbations, from the API, the CLI and YAML.

``run_permutation_test(perturbations=...)``, ``--perturbations`` and the top-level config key
``perturbations:`` must all give the same restricted test. These tests pin that

1. the allowlist restricts the test to the listed perturbations plus the control, on the
   in-memory and the low-memory path, and that it is a restricted TEST, not a filtered report;
2. ``--perturbations`` and the top-level YAML key reach the driver, and the flag overrides the key;
3. a config written without it is unchanged (no new key), and one written with it round-trips;
4. the CLI gives byte-identical outputs to the API.
"""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml

import pertscan.cli as cli
from pertscan import PermTestConfig, load_config, run_permutation_test

KW = dict(partition_column="ct", perturbation_column="pert", control_condition="control",
          top_n_features=5, n_reps=30, n_jobs=1, min_cells_per_perturbation=10,
          min_cells_per_pert_per_ct=10, already_normalized=True, verbose=False)


def _screen(seed=0, n_genes=30):
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    for name, n in (("control", 150), ("a", 50), ("b", 50), ("c", 50), ("d", 50)):
        X = rng.normal(1.0, 1.0, size=(n, n_genes))
        if name == "a":
            X[:, :5] += 2.0
        blocks.append(X)
        labels += [name] * n
    obs = pd.DataFrame({"ct": "one", "pert": labels}, index=[f"c{i}" for i in range(len(labels))])
    return ad.AnnData(np.vstack(blocks).astype(np.float32), obs=obs,
                      var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]))


@pytest.mark.parametrize("low_memory", [False, True])
def test_only_listed_perturbations_are_tested(tmp_path, low_memory):
    h5 = tmp_path / "s.h5ad"
    _screen().write_h5ad(h5)
    res = run_permutation_test(str(h5), perturbations=["a", "c"], low_memory=low_memory, **KW)
    assert sorted(res.sam_fdr_df.perturbation) == ["a", "c"]
    assert sorted(res.cell_counts_df.perturbation) == ["a", "c"]
    full = run_permutation_test(str(h5), low_memory=low_memory, **KW)
    assert sorted(full.sam_fdr_df.perturbation) == ["a", "b", "c", "d"]
    # a restricted test, not a filtered report: the other arms' cells leave the null pool too
    sub = res.sam_fdr_df.set_index("perturbation").null_mean_l2
    assert not np.allclose(sub.values, full.sam_fdr_df.set_index("perturbation")
                           .null_mean_l2.loc[sub.index].values)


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
    base = ["run", "--h5ad", "x.h5ad", "--partition-column", "ct", "--perturbation-column", "p",
            "--control", "c"]
    _cli(base + ["--perturbations", "a", "b"])
    assert captured["perturbations"] == ["a", "b"]
    captured.clear()
    _cli(base)
    assert captured["perturbations"] is None, "all perturbations unless asked"


def test_yaml_key_is_read_and_the_flag_overrides_it(tmp_path, captured):
    cfg = {"data": {"h5ad": "d.h5ad"}, "columns": {"cell_type": "ct", "perturbation": "p",
                                                   "control": "c"},
           "perturbations": ["a", "b"]}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    _cli(["run", "--config", str(p)])
    assert captured["perturbations"] == ["a", "b"]
    captured.clear()
    _cli(["run", "--config", str(p), "--perturbations", "c"])
    assert captured["perturbations"] == ["c"]
    del cfg["perturbations"]
    p.write_text(yaml.safe_dump(cfg))
    captured.clear()
    _cli(["run", "--config", str(p)])
    assert captured["perturbations"] is None


def test_saved_config_without_the_option_has_no_new_key(tmp_path):
    c = PermTestConfig(h5ad="d.h5ad", cell_type_column="ct", perturbation_column="p",
                       control_condition="c")
    assert "perturbations" not in c.to_yaml_dict()
    assert list(c.to_yaml_dict()) == ["data", "columns", "cell_types", "params", "output"]
    c.perturbations = ["a", "b"]
    assert list(c.to_yaml_dict()) == ["data", "columns", "cell_types", "perturbations",
                                      "params", "output"]
    c.save(tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").perturbations == ["a", "b"]


def test_cli_end_to_end_matches_the_api(tmp_path):
    h5 = tmp_path / "s.h5ad"
    _screen().write_h5ad(h5)
    run_permutation_test(str(h5), perturbations=["a", "c"], **KW).write(
        tmp_path / "api" / "stats", tmp_path / "api" / "sig")
    cli.main(["run", "--h5ad", str(h5), "--partition-column", "ct", "--perturbation-column",
              "pert", "--control", "control", "--perturbations", "a", "c", "--top-n", "5",
              "--n-reps", "30", "--n-jobs", "1", "--min-cells-per-pert", "10",
              "--min-cells-per-pert-per-ct", "10", "--already-normalized",
              "--stats-dir", str(tmp_path / "cli" / "stats"),
              "--significance-dir", str(tmp_path / "cli" / "sig")])
    for f in ("stats/sam_fdr_df.tsv", "stats/cell_counts.tsv", "sig/pval_df_one.tsv"):
        assert (tmp_path / "cli" / f).read_bytes() == (tmp_path / "api" / f).read_bytes()
