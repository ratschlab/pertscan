"""No gene-level s0 from the CLI (``--gene-s0 none``) and from YAML (``gene_s0_percentile: null``).

``gene_s0_percentile=None`` in the Python API turns the gene-level s0 off, so genes are ranked
by the unmoderated Welch t. The CLI and YAML can say the same. A run that does not mention the
setting keeps the default, 5. These tests pin that

1. both spellings reach the driver as None, from a flags-only run, a config, and ``init``;
2. they give byte-identical outputs to the API's None, and different ones from the default;
3. a run that does not mention the setting still gets 5.
"""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml

import pertscan.cli as cli
from pertscan import PermTestConfig, load_config, run_permutation_test

FLAGS = ["run", "--h5ad", "x.h5ad", "--partition-column", "ct", "--perturbation-column", "p",
         "--control", "c"]
CFG = {"data": {"h5ad": "d.h5ad"},
       "columns": {"cell_type": "ct", "perturbation": "p", "control": "c"}}


@pytest.fixture
def captured(monkeypatch):
    """Run cmd_run up to the point it would call the driver, and keep the arguments."""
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


def _cfg(tmp_path, params):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump({**CFG, "params": params}))
    return str(p)


# ---------------------------------------------------------------- plumbing --------------------

@pytest.mark.parametrize("spelling", ["none", "None", "NONE"])
def test_cli_none_reaches_the_driver_flags_only(captured, spelling):
    _cli(FLAGS + ["--gene-s0", spelling])
    assert captured["gene_s0_percentile"] is None


def test_cli_none_overrides_a_config(tmp_path, captured):
    _cli(["run", "--config", _cfg(tmp_path, {"gene_s0_percentile": 1.0}), "--gene-s0", "none"])
    assert captured["gene_s0_percentile"] is None


def test_yaml_null_is_read_and_a_flag_still_overrides_it(tmp_path, captured):
    cfg = _cfg(tmp_path, {"gene_s0_percentile": None})
    assert "gene_s0_percentile: null" in open(cfg).read()
    assert load_config(cfg).gene_s0_percentile is None
    _cli(["run", "--config", cfg])
    assert captured["gene_s0_percentile"] is None
    captured.clear()
    _cli(["run", "--config", cfg, "--gene-s0", "7"])
    assert captured["gene_s0_percentile"] == 7.0


def test_yaml_string_none_means_null_too(tmp_path):
    assert load_config(_cfg(tmp_path, {"gene_s0_percentile": "none"})).gene_s0_percentile is None


def test_the_default_is_5_by_every_route(tmp_path, captured):
    """A run that never mentions the setting keeps the default 5, by every route."""
    _cli(FLAGS)
    assert captured["gene_s0_percentile"] == 5
    captured.clear()
    cfg = _cfg(tmp_path, {})
    assert load_config(cfg).gene_s0_percentile == 5.0
    _cli(["run", "--config", cfg])
    assert captured["gene_s0_percentile"] == 5.0
    captured.clear()
    _cli(FLAGS + ["--gene-s0", "2.5"])
    assert captured["gene_s0_percentile"] == 2.5


def test_a_bad_value_is_refused(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(FLAGS + ["--gene-s0", "off"])
    assert e.value.code == 2
    assert "expected a percentile or 'none'" in capsys.readouterr().err


def test_saved_config_round_trips_null(tmp_path):
    c = PermTestConfig(h5ad="d.h5ad", cell_type_column="ct", perturbation_column="p",
                       control_condition="c", gene_s0_percentile=None)
    c.save(tmp_path / "c.yaml")
    assert "gene_s0_percentile: null" in (tmp_path / "c.yaml").read_text()
    assert load_config(tmp_path / "c.yaml").gene_s0_percentile is None


# ---------------------------------------------------------------- end to end ------------------

def _screen(seed=0, n_genes=40):
    """control + one real effect + three nulls, with sparse low-variance genes, so that s0
    decides which genes the permuted replicates select."""
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    for name, n in (("control", 200), ("real", 60), ("n1", 60), ("n2", 60), ("n3", 60)):
        X = rng.normal(1.0, 1.0, size=(n, n_genes))
        X[:, 30:] = rng.random((n, n_genes - 30)) < 0.03      # sparse genes, tiny SE
        if name == "real":
            X[:, :8] += 1.5
        blocks.append(X)
        labels += [name] * n
    obs = pd.DataFrame({"ct": "one", "pert": labels}, index=[f"c{i}" for i in range(len(labels))])
    return ad.AnnData(np.vstack(blocks).astype(np.float32), obs=obs,
                      var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]))


def test_cli_and_yaml_none_reproduce_the_api_byte_for_byte(tmp_path):
    h5 = tmp_path / "s.h5ad"
    _screen().write_h5ad(h5)
    kw = dict(partition_column="ct", perturbation_column="pert", control_condition="control",
              top_n_features=10, n_reps=40, n_jobs=1, min_cells_per_perturbation=10,
              min_cells_per_pert_per_ct=10, already_normalized=True, verbose=False)
    run_permutation_test(str(h5), gene_s0_percentile=None, **kw).write(
        tmp_path / "api" / "stats", tmp_path / "api" / "sig")
    run_permutation_test(str(h5), **kw).write(tmp_path / "default" / "stats",
                                              tmp_path / "default" / "sig")

    flags = ["--top-n", "10", "--n-reps", "40", "--n-jobs", "1", "--min-cells-per-pert", "10",
             "--min-cells-per-pert-per-ct", "10", "--already-normalized"]
    cli.main(["run", "--h5ad", str(h5), "--partition-column", "ct", "--perturbation-column",
              "pert", "--control", "control", "--gene-s0", "none", *flags,
              "--stats-dir", str(tmp_path / "cli" / "stats"),
              "--significance-dir", str(tmp_path / "cli" / "sig")])
    cfg = PermTestConfig(h5ad=str(h5), cell_type_column="ct", perturbation_column="pert",
                         control_condition="control", already_normalized=True,
                         top_n_features=10, gene_s0_percentile=None, n_reps=40, n_jobs=1,
                         min_cells_per_perturbation=10, min_cells_per_pert_per_ct=10,
                         stats_dir=str(tmp_path / "yaml" / "stats"),
                         significance_dir=str(tmp_path / "yaml" / "sig"))
    cfg.save(tmp_path / "cfg.yaml")
    cli.main(["run", "--config", str(tmp_path / "cfg.yaml")])

    def files(run):
        return [(tmp_path / run / "stats" / "sam_fdr_df.tsv").read_bytes(),
                (tmp_path / run / "stats" / "cell_counts.tsv").read_bytes(),
                (tmp_path / run / "sig" / "pval_df_one.tsv").read_bytes()]

    assert files("cli") == files("api")
    assert files("yaml") == files("api")
    assert files("default")[0] != files("api")[0], "s0 off must change the numbers"


def test_init_writes_null_only_when_asked(tmp_path):
    h5 = tmp_path / "s.h5ad"
    _screen().write_h5ad(h5)
    base = ["init", "--h5ad", str(h5), "--partition-column", "ct", "--perturbation-column",
            "pert", "--control", "control"]
    cli.main(base + ["--out", str(tmp_path / "default.yaml")])
    cli.main(base + ["--gene-s0", "none", "--out", str(tmp_path / "off.yaml")])
    assert load_config(tmp_path / "default.yaml").gene_s0_percentile == 5.0
    assert "gene_s0_percentile: 5\n" in (tmp_path / "default.yaml").read_text()
    assert load_config(tmp_path / "off.yaml").gene_s0_percentile is None
