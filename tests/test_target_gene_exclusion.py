"""Excluding a perturbation's own target gene from its selected features.

Where a perturbation depletes its own transcript, that gene carries a large |d| and is
essentially guaranteed to be selected -- so part of the distance measures that the guide
worked rather than any downstream consequence. These pin the opt-in behaviour.
"""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from pertscan import run_permutation_test
from pertscan.features import de_top_n_genes, de_top_n_genes_sorted


def _moments(n_genes=20):
    """Group 1's gene 0 is driven far from control; everything else is flat."""
    mean = np.zeros((3, n_genes))
    mean[1, 0] = 10.0          # the "target gene" of group 1
    mean[1, 5] = 3.0           # a genuine downstream effect
    std = np.ones((3, n_genes))
    counts = np.array([100.0, 100.0, 100.0])
    return mean, std, counts


@pytest.mark.parametrize("selector", [de_top_n_genes, de_top_n_genes_sorted])
def test_the_target_gene_is_selected_unless_it_is_blocked(selector):
    mean, std, counts = _moments()
    picked = selector(mean, std, counts, ctrl_group=0, top_n=3, gene_s0_percentile=None)
    assert 0 in picked[1], "the strongest gene should be selected when nothing is blocked"

    blocked = selector(mean, std, counts, ctrl_group=0, top_n=3, gene_s0_percentile=None,
                       blocked={1: np.array([0])})
    assert 0 not in blocked[1], "gene 0 was blocked for group 1 and must not be selected"
    assert 5 in blocked[1], "blocking one gene must not disturb the rest of the ranking"


def test_blocking_is_per_group_not_global():
    mean, std, counts = _moments()
    mean[2, 0] = 10.0                       # group 2 moves the same gene
    out = de_top_n_genes(mean, std, counts, ctrl_group=0, top_n=3, gene_s0_percentile=None,
                         blocked={1: np.array([0])})
    assert 0 not in out[1]
    assert 0 in out[2], "group 2 did not block gene 0 and should still select it"


def _screen(seed=0, n_cells=60, n_genes=30):
    """Two perturbations named after genes that exist in var_names."""
    rng = np.random.default_rng(seed)
    genes = [f"g{i}" for i in range(n_genes)]
    labels, blocks = [], []
    for name, tgt in (("control", None), ("g0", 0), ("g1", 1)):
        X = rng.normal(1.0, 0.3, size=(n_cells, n_genes))
        if tgt is not None:
            X[:, tgt] += 6.0                # a big self-effect
            X[:, 20] += 0.9                 # a modest downstream one
        blocks.append(X)
        labels += [name] * n_cells
    return ad.AnnData(np.vstack(blocks).astype(np.float32),
                      obs=pd.DataFrame({"pert": labels, "ct": "one"},
                                       index=[f"c{i}" for i in range(3 * n_cells)]),
                      var=pd.DataFrame(index=genes))


def test_blocking_the_target_gene_shrinks_the_observed_distance():
    A = _screen()
    kw = dict(partition_column="ct", perturbation_column="pert", control_condition="control",
              top_n_features=3, n_reps=30, n_jobs=1, already_normalized=True,
              min_cells_per_perturbation=10, min_cells_per_pert_per_ct=10, verbose=False)
    off = run_permutation_test(A, **kw)
    on = run_permutation_test(A, exclude_target_gene=True, **kw)
    assert off.params["exclude_target_gene"] is False
    assert on.params["exclude_target_gene"] is True

    # rep 1 is the unshuffled observation
    d_off = off.master_df[off.master_df.rep == 1].set_index("perturbation").l2
    d_on = on.master_df[on.master_df.rep == 1].set_index("perturbation").l2
    for g in ("g0", "g1"):
        assert d_on[g] < d_off[g], f"{g}: blocking its own gene should reduce the distance"


def test_a_label_that_names_no_gene_blocks_nothing():
    """Non-targeting labels and multi-gene labels must pass through untouched."""
    A = _screen()
    A.obs["pert"] = A.obs["pert"].replace({"g1": "not_a_gene"})
    kw = dict(partition_column="ct", perturbation_column="pert", control_condition="control",
              top_n_features=3, n_reps=30, n_jobs=1, already_normalized=True,
              min_cells_per_perturbation=10, min_cells_per_pert_per_ct=10, verbose=False)
    off = run_permutation_test(A, **kw)
    on = run_permutation_test(A, exclude_target_gene=True, **kw)
    d_off = off.master_df[off.master_df.rep == 1].set_index("perturbation").l2
    d_on = on.master_df[on.master_df.rep == 1].set_index("perturbation").l2
    assert d_on["not_a_gene"] == pytest.approx(d_off["not_a_gene"]), \
        "a label matching no var_name must leave its distance unchanged"
    assert d_on["g0"] < d_off["g0"], "the label that does match a gene should still be blocked"
