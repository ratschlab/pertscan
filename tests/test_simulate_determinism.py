"""The determinism contract.

The simulator's whole value is that a seed reproduces a dataset exactly. Nothing in the code
raises when that breaks. You just get different data, silently. These tests are the guard.

THE GOLDEN DIGESTS COME FROM AN INDEPENDENT IMPLEMENTATION OF THE GENERATOR, not from this
code. A digest computed from the implementation it is meant to protect certifies nothing.

A LIMIT ON THE GUARANTEE
------------------------
A seed reproduces a dataset exactly *within* a numpy version, but not across all of them.
`thin.py` draws from `Generator.binomial`, and numpy freezes only the legacy `RandomState`
streams (NEP 19). `Generator` distribution methods are explicitly allowed to change algorithm
between releases. numpy 1.26.4 and numpy 2.2.6 both reproduce all eight digests. numpy 2.5.2
reproduces five. It differs on `ballast` at both seeds and on `mixed` seed 0.

Where the versions differ, only the realised counts move. The ground-truth tables (the arms,
the affected genes, the effect sizes, the penetrance targets) are bit-identical on all three.
So the DESIGN of a simulated screen is portable and its REALISATION is not.

To reproduce a simulated screen exactly, pin numpy to the version the data was generated with,
or regenerate the screen rather than assuming a stored seed gives the same counts. The `data`
half of the digest is therefore asserted only on a numpy known to reproduce it. The `truth`
half is asserted everywhere, since it is stable.
"""
import hashlib

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from pertscan.simulate import STREAM_NAMES, cross_probes, make_streams, simulate
from pertscan.simulate.pool import check_count_pool

N_CELLS, N_GENES = 4000, 300
CONTROL = "Non_target"

#: from an independent implementation of the generator (see the module docstring)
GOLDEN = {
    ("plain", 0): "1b8277709fb70a93",
    ("plain", 1): "82d0bd5810184d22",
    ("mixed", 0): "239ce03e6c5a26b7",
    ("mixed", 1): "3f13471b26a96cf8",
    ("ballast", 0): "ace718764066b538",
    ("ballast", 1): "39b6a36e6982292d",
    ("matched_null", 0): "348a81880fd8606d",
    ("matched_null", 1): "ec1b5fc1c4b46b04",
}

#: The two halves of GOLDEN, so a failure can say WHICH moved. They come from a stack that
#: reproduces all eight combined digests above, so they inherit that provenance. They
#: decompose the reference values and are not re-minted from this implementation.
DATA_GOLDEN = {
    ("ballast", 0): "7f3be9dab33d5739",
    ("ballast", 1): "b7bb9ba8c6967ac8",
    ("matched_null", 0): "f75579043a6a6fd5",
    ("matched_null", 1): "5923b6b9c3beb3b9",
    ("mixed", 0): "387c45af92fe8664",
    ("mixed", 1): "4ca6114206b56a9c",
    ("plain", 0): "c314306bc5f66f7b",
    ("plain", 1): "640f20d04790c88e",
}

TRUTH_GOLDEN = {
    ("ballast", 0): "cf81c3f20b6c6c2b",
    ("ballast", 1): "94cb4828e3ecd2d6",
    ("matched_null", 0): "3105c38d91c93a2f",
    ("matched_null", 1): "3f375cd9938baf0f",
    ("mixed", 0): "2662e9b3dff3e8f0",
    ("mixed", 1): "0f4ee5f552edebef",
    ("plain", 0): "9f31531c608d63de",
    ("plain", 1): "f44caf9ededbb7f9",
}

CASES = {
    "plain":        dict(log2fc=[0.5, 1.0], S=[20]),
    "mixed":        dict(log2fc=[1.0], S=[5, 20, 60]),
    "ballast":      dict(log2fc=[1.0], S=[20], target_library_loss=0.30),
    "matched_null": dict(log2fc=[1.0], S=[20], matched_null=True),
}


def _pool(seed=11, rate=40.0):
    rng = np.random.default_rng(seed)
    mu = rate * np.exp(rng.normal(0, 1.2, size=N_GENES))
    X = sp.csr_matrix(rng.poisson(mu[None, :], size=(N_CELLS, N_GENES)).astype(np.int32))
    return ad.AnnData(X, obs=pd.DataFrame(index=[f"c{i}" for i in range(N_CELLS)]),
                      var=pd.DataFrame(index=[f"g{i}" for i in range(N_GENES)]))


def _run(case, seed):
    cfg = dict(CASES[case])
    return simulate(_pool(), cross_probes(log2fc=cfg.pop("log2fc"),
                                          n_affected_genes=cfg.pop("S"), n_cells=[25, 100]),
                    master_seed=seed, n_control=200, null_probe_sizes=[25, 25, 100, 100],
                    filler_sizes=np.array([80, 100, 120]), penetrance=0.7, n_strata=5,
                    min_detection=0.0, max_library_loss=0.95,
                    perturbation_column="sim_pert", control_name=CONTROL,
                    partition_column="predicted_group", partition_value="sim",
                    verbose=False, **cfg)


def _data_digest(screen):
    """The simulated dataset itself: counts, penetrance flags, arm labels.

    Every byte here is integer or bool, so this cannot move for formatting reasons --
    if it changes, the generator genuinely produced different data.
    """
    h = hashlib.blake2b(digest_size=8)
    X = screen.adata.X.tocsr()
    for arr in (X.indptr, X.indices, X.data, screen.adata.obs.is_penetrant.to_numpy()):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update("\x1f".join(screen.adata.obs.sim_pert.astype(str)).encode())
    return h.hexdigest()


def _truth_digest(screen):
    """The ground-truth tables, hashed through ``str()`` of each cell.

    This half is NOT purely a property of the generator: it renders floats via str(),
    so a pandas or numpy release that changes scalar formatting or a column's dtype
    moves it while the simulated data is untouched. That is why it is digested
    separately -- see the failure message in test_golden_simulation_digest.
    """
    h = hashlib.blake2b(digest_size=8)
    for d in (screen.perturbation_truth, screen.gene_truth):
        if len(d):
            h.update("\x1f".join(map(str, d.to_numpy().ravel())).encode())
    return h.hexdigest()


def _digest(screen):
    h = hashlib.blake2b(digest_size=8)
    X = screen.adata.X.tocsr()
    for arr in (X.indptr, X.indices, X.data, screen.adata.obs.is_penetrant.to_numpy()):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update("\x1f".join(screen.adata.obs.sim_pert.astype(str)).encode())
    for d in (screen.perturbation_truth, screen.gene_truth):
        if len(d):
            h.update("\x1f".join(map(str, d.to_numpy().ravel())).encode())
    return h.hexdigest()


#: numpy minor versions verified to reproduce the reference counts. 1.26 and 2.2 do. 2.5
#: does not. Where between 2.2 and 2.5 the counts start to differ is not known. Add a version
#: here only after checking it against the golden digests, never to make CI green.
#:
#: 1.26 matters most. environment.yml pins numpy 1.26.4, which reproduces all eight digests,
#: truth and data. Without it listed, CI would assert the realised counts only on numpy
#: versions that the pinned environment does not use.
NUMPY_REPRODUCES = {"1.26", "2.2"}
_NP_MINOR = ".".join(np.__version__.split(".")[:2])


@pytest.mark.parametrize("case,seed", sorted(GOLDEN))
def test_golden_simulation_digest(case, seed):
    """A seed must reproduce the reference digests bit for bit.

    If this fails the simulator has changed, and every dataset produced from a stored seed is
    now a different dataset. Do not re-mint the constant to make it pass without establishing
    WHY the output moved.
    """
    screen = _run(case, seed)

    # Stable on every stack: the design of the screen, not its realisation.
    assert _truth_digest(screen) == TRUTH_GOLDEN[(case, seed)], (
        f"{case}/seed{seed}: the ground-truth tables moved. These do NOT depend on "
        f"Generator.binomial, so this is a real change in what the simulator planned.")

    if _NP_MINOR not in NUMPY_REPRODUCES:
        pytest.skip(
            f"numpy {np.__version__}: Generator.binomial is not stream-frozen across "
            f"numpy releases (NEP 19), so the realised counts are only pinned on "
            f"{sorted(NUMPY_REPRODUCES)}. The truth tables were checked above.")

    got = _digest(screen)
    if got != GOLDEN[(case, seed)]:
        data_ok = _data_digest(screen) == DATA_GOLDEN[(case, seed)]
        which = ("the TRUTH TABLES only -- the simulated data is unchanged, so this is a "
                 "formatting/dtype change in pandas or numpy, not the generator"
                 if data_ok else
                 "the SIMULATED DATA -- the generator produced a different dataset")
        pytest.fail(
            f"{case}/seed{seed} no longer reproduces the reference digests.\n"
            f"  combined {got} != {GOLDEN[(case, seed)]}\n"
            f"  what moved: {which}\n"
            f"  data digest  {_data_digest(screen)} (expected {DATA_GOLDEN[(case, seed)]})\n"
            f"  truth digest {_truth_digest(screen)} (expected {TRUTH_GOLDEN[(case, seed)]})")


def test_stream_names_are_frozen():
    """STREAM_NAMES is APPEND-ONLY.

    make_streams spawns children positionally, so removing a name re-keys every later stream.
    `signs` in particular looks like dead code -- balance_signs never draws from it -- and
    deleting it would move `thin` from child 5 to child 4 and change every count ever produced.
    """
    assert STREAM_NAMES == ("arms", "sizes", "penetrance", "genes", "signs", "thin")


def test_thin_stream_is_child_five():
    """Pins the positional keying that STREAM_NAMES implies, independent of the tuple itself."""
    ref = np.random.default_rng(np.random.SeedSequence(0).spawn(6)[5]).binomial([10] * 5, [.3] * 5)
    assert np.array_equal(make_streams(0)["thin"].binomial([10] * 5, [.3] * 5), ref)


def test_cross_probes_keeps_the_stream_order():
    """The `for lam ... for S ... for n` order is the RNG consumption order."""
    got = [(p.log2fc, p.n_affected_genes, p.n_cells)
           for p in cross_probes(log2fc=[0.5, 1.0], n_affected_genes=[10, 20], n_cells=[25, 100])]
    assert got == [(lam, S, n) for lam in [0.5, 1.0] for S in [10, 20] for n in [25, 100]]


def test_probe_order_is_the_callers_order():
    """Sorting or de-duplicating a probe list silently changes which arm gets which genes."""
    from pertscan.simulate import Probe
    a = [Probe(n_cells=25, n_affected_genes=10, log2fc=1.0),
         Probe(n_cells=100, n_affected_genes=40, log2fc=1.0)]
    kw = dict(master_seed=0, n_control=200, null_probe_sizes=[25, 100],
              filler_sizes=np.array([80, 100, 120]), n_strata=5, min_detection=0.0,
              max_library_loss=0.95, perturbation_column="sim_pert", control_name=CONTROL,
              verbose=False)
    fwd = simulate(_pool(), a, **kw).perturbation_truth
    rev = simulate(_pool(), a[::-1], **kw).perturbation_truth
    fwd_p = fwd[fwd.is_planted].n_affected_genes.tolist()
    rev_p = rev[rev.is_planted].n_affected_genes.tolist()
    assert fwd_p == [10, 40] and rev_p == [40, 10]


def test_pool_must_be_canonical_csr():
    """Unsorted indices change which binomial draw lands on which gene."""
    X = sp.csr_matrix(np.array([[1, 2], [3, 4]], dtype=np.int32))
    X.indices = X.indices[::-1].copy()
    X.has_sorted_indices = False
    with pytest.raises(ValueError, match="canonical CSR"):
        check_count_pool(X)


def test_numpy_generator_canary():
    """Pins numpy's own stream, independent of our code.

    If this fails, numpy changed its Generator algorithm: every golden digest above must be
    re-minted and the numpy version pinned. Nothing in pertscan can prevent that.
    """
    sq = np.random.SeedSequence(0).spawn(6)
    assert np.random.default_rng(sq[5]).binomial([10] * 3, [0.3] * 3).tolist() == [2, 4, 3]
    assert np.random.default_rng(sq[0]).permutation(5).tolist() == [0, 3, 2, 1, 4]
