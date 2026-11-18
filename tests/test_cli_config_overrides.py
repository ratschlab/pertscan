"""`pertscan run --config` applies the flags given with it, and invents no others.

`run` accepts --top-n, --gene-s0, --s0, --min-cells-per-pert, --min-cells-per-pert-per-ct,
--already-normalized and --cell-types next to --config. A flag that is given overrides the
YAML, so a command that sets top_n=200 runs at 200 whatever the YAML says.

A flag that is not given leaves the YAML value alone. On the `run` subparser every overridable
flag therefore defaults to None, and the real default is applied in the flags-only branch of
cmd_run. With real argparse defaults, a plain `pertscan run --config cfg.yaml` would silently
overwrite a YAML `top_n_features: 200` with argparse's 100 on every run.
test_bare_config_run_changes_nothing fails if those Nones become real defaults.

`init`'s copies of the same flags (in _add_common_knobs) DO keep real defaults, because
cmd_init reads them directly. They look like duplicates and are not.
"""
import pytest
import yaml

import pertscan.cli as cli


CFG = {
    "data": {"h5ad": "data.h5ad", "already_normalized": True},
    "columns": {"cell_type": "ct", "perturbation": "pert", "control": "ctrl"},
    "cell_types": ["A", "B"],
    "params": {
        "top_n_features": 200,
        "gene_s0_percentile": 1.0,
        "s0_percentile": 2.0,
        "min_cells_per_perturbation": 77,
        "min_cells_per_pert_per_ct": 88,
        "exclude_target_gene": True,
        "n_reps": 500,
    },
}

BASE = ["run", "--config"]


@pytest.fixture
def cfg_file(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(CFG))
    return str(p)


@pytest.fixture
def captured(monkeypatch):
    """Run cmd_run up to the point it would call the driver, and keep the config."""
    seen = {}

    def fake_run(h5ad, **kw):
        seen.update(kw)
        seen["h5ad"] = h5ad
        raise SystemExit(0)          # stop before any real work

    monkeypatch.setattr("pertscan.driver.run_permutation_test", fake_run)
    return seen


def run(argv, captured):
    try:
        cli.main(argv)
    except SystemExit:
        pass
    return captured


def test_bare_config_run_changes_nothing(cfg_file, captured):
    """Every YAML value survives a run without override flags."""
    got = run(BASE + [cfg_file], captured)
    assert got["top_n_features"] == 200
    assert got["gene_s0_percentile"] == 1.0
    assert got["s0_percentile"] == 2.0
    assert got["min_cells_per_perturbation"] == 77
    assert got["min_cells_per_pert_per_ct"] == 88
    assert got["already_normalized"] is True
    assert got["exclude_target_gene"] is True
    assert got["n_reps"] == 500
    assert got["cell_types"] == ["A", "B"]


@pytest.mark.parametrize("flag,value,key,expect", [
    (["--top-n", "50"], None, "top_n_features", 50),
    (["--gene-s0", "9"], None, "gene_s0_percentile", 9.0),
    (["--s0", "8"], None, "s0_percentile", 8.0),
    (["--min-cells-per-pert", "5"], None, "min_cells_per_perturbation", 5),
    (["--min-cells-per-pert-per-ct", "6"], None, "min_cells_per_pert_per_ct", 6),
    (["--n-reps", "7"], None, "n_reps", 7),
])
def test_each_flag_actually_overrides_the_config(cfg_file, captured, flag, value, key, expect):
    got = run(BASE + [cfg_file] + flag, captured)
    assert got[key] == expect


def test_no_exclude_target_gene_can_turn_a_config_off(cfg_file, captured):
    """The option can be switched both ways from the command line, whatever the config says,
    so runs with and without the target gene can be compared."""
    assert run(BASE + [cfg_file], captured)["exclude_target_gene"] is True
    captured.clear()
    assert run(BASE + [cfg_file, "--no-exclude-target-gene"], captured)["exclude_target_gene"] is False


# ---------------------------------------------------------------------------
# control_in_shuffle and signed_selection are PermTestConfig fields honoured from YAML. Each also
# has a flag. Without one, the flags-only path would pin it to the dataclass default and a user
# could not change it.
# ---------------------------------------------------------------------------

def test_control_in_shuffle_is_reachable_and_defaults_true(cfg_file, captured):
    assert run(BASE + [cfg_file], captured)["control_in_shuffle"] is True
    captured.clear()
    assert run(BASE + [cfg_file, "--no-control-in-shuffle"],
               captured)["control_in_shuffle"] is False


def test_signed_selection_is_reachable_and_defaults_false(cfg_file, captured):
    assert run(BASE + [cfg_file], captured)["signed_selection"] is False
    captured.clear()
    assert run(BASE + [cfg_file, "--signed-selection"], captured)["signed_selection"] is True


@pytest.mark.parametrize("flag,key,expect", [
    ("--no-control-in-shuffle", "control_in_shuffle", False),
    ("--signed-selection", "signed_selection", True),
])
def test_flags_work_without_a_config(captured, flag, key, expect):
    """The flags-only branch builds PermTestConfig by hand, so it can drift from the
    config branch. Both paths have to honour the same flags."""
    got = run(["run", "--h5ad", "d.h5ad", "--cell-type-column", "ct",
               "--perturbation-column", "pert", "--control", "ctrl", flag], captured)
    assert got[key] is expect


def test_every_analysis_knob_is_reachable_from_the_cli(monkeypatch):
    """Every PermTestConfig field that changes what is COMPUTED has a CLI flag.

    A field that no flag can set is invisible to anyone not hand-writing YAML. Output-location
    fields are excluded, because they change where results land, not what they are.
    """
    import dataclasses

    from pertscan.config import PermTestConfig

    seen = {}
    monkeypatch.setattr(cli, "cmd_run", lambda args: seen.update(vars(args)))
    cli.main(["run", "--h5ad", "d.h5ad", "--cell-type-column", "ct",
              "--perturbation-column", "pert", "--control", "ctrl"])

    OUTPUT_ONLY = {"stats_dir", "significance_dir", "file_prefix"}
    ALIASED = {"cell_type_column": "partition_column", "control_condition": "control"}
    missing = []
    for f in dataclasses.fields(PermTestConfig):
        if f.name in OUTPUT_ONLY or f.name in seen or ALIASED.get(f.name) in seen:
            continue
        missing.append(f.name)
    assert not missing, f"PermTestConfig fields with no CLI flag: {missing}"


@pytest.mark.parametrize("flag", [
    ["--h5ad", "other.h5ad"],
    ["--partition-column", "tissue"],
    ["--perturbation-column", "guide"],
    ["--control", "NT"],
])
def test_dataset_defining_flags_are_refused_with_config(cfg_file, capsys, flag):
    """Silently running the config's h5ad when the caller named another file is the
    worst failure available here, so these are an error, not an override."""
    with pytest.raises(SystemExit) as e:
        cli.main(BASE + [cfg_file] + flag)
    msg = str(e.value)
    assert "--config" in msg and "define the dataset" in msg


def test_flags_only_defaults_are_applied(captured):
    """Without --config the real defaults come from cmd_run, not from argparse."""
    got = run(["run", "--h5ad", "x.h5ad", "--partition-column", "ct",
               "--perturbation-column", "p", "--control", "c"], captured)
    assert got["top_n_features"] == 100
    assert got["gene_s0_percentile"] == 5
    assert got["s0_percentile"] == 5
    assert got["min_cells_per_perturbation"] == 40
    assert got["min_cells_per_pert_per_ct"] == 40
    assert got["already_normalized"] is False
    assert got["exclude_target_gene"] is False


def test_exclude_target_gene_is_reachable_from_the_flags_only_path(captured):
    """A flags-only run can switch target-gene exclusion on."""
    got = run(["run", "--h5ad", "x.h5ad", "--partition-column", "ct",
               "--perturbation-column", "p", "--control", "c",
               "--exclude-target-gene"], captured)
    assert got["exclude_target_gene"] is True
