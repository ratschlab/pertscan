"""Build the small control-cell pool the tutorial simulates from.

The pool ships with the repository as ``examples/data/example_pool.h5ad``; this script shows how
it was built, and there is no need to run it for the tutorial.

The pool must be REAL cells. The simulator's expression strata and its mass-balanced sign
assignment both exist because expression is heavy-tailed: on a flat synthetic pool the 20 strata
are near-identical, the greedy sign partition is indistinguishable from a coin flip, and
``mass_imbalance_floor_frac`` is meaningless. A tutorial built on that would demonstrate
machinery doing nothing.

Defaults to scanpy's pbmc3k (peripheral blood mononuclear cells, 10x Genomics) -- real UMI
counts, scanpy is already a pertscan dependency, and the download is small and cached. Point
``--h5ad`` at your own raw-count file to use that instead.

    python examples/make_example_pool.py
    python examples/make_example_pool.py --h5ad my_controls.h5ad --n-cells 800 --n-genes 300 \
        --out my_pool.h5ad

The committed ``examples/data/example_pool.h5ad`` (1,800 x 1,500, int32 CSR) is byte-identical
to the output of this script at its defaults (``--n-cells 1800 --n-genes 1500
--min-detection 0.10 --seed 0``) against scanpy's pbmc3k. Other settings without ``--out``
overwrite the shipped pool, and the tutorial's results then change. If you run this from the
repo root, scanpy reuses the cached ``data/pbmc3k_raw.h5ad`` rather than re-downloading.
"""
import argparse

import numpy as np
import scipy.sparse as sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", default=None, help="raw-count h5ad; default: scanpy pbmc3k")
    ap.add_argument("--out", default="examples/data/example_pool.h5ad")
    ap.add_argument("--n-cells", type=int, default=1800)
    ap.add_argument("--n-genes", type=int, default=1500)
    ap.add_argument("--min-detection", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import scanpy as sc
    adata = sc.read_h5ad(a.h5ad) if a.h5ad else sc.datasets.pbmc3k()
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    if X.data.size and not np.allclose(X.data, np.round(X.data)):
        raise SystemExit(f"{a.h5ad or 'pbmc3k'}: .X is not raw counts")

    # keep the genes the simulator could actually target, then the most expressed of those --
    # a pool of near-absent genes would make every stratum a floor of zeros
    detection = np.asarray((X > 0).mean(axis=0)).ravel()
    mu = np.asarray(X.mean(axis=0)).ravel()
    eligible = np.flatnonzero((detection >= a.min_detection) & (mu > 0))
    genes = eligible[np.argsort(-mu[eligible])[:a.n_genes]]
    genes.sort()

    rng = np.random.default_rng(a.seed)
    cells = np.sort(rng.choice(adata.n_obs, size=min(a.n_cells, adata.n_obs), replace=False))

    out = adata[cells, genes].copy()
    Y = out.X.tocsr() if sp.issparse(out.X) else sp.csr_matrix(out.X)
    Y.sum_duplicates(); Y.sort_indices()
    out.X = Y.astype(np.int32)
    # the pool's own labels are irrelevant, because arms are assigned at random
    out.obs = out.obs[[]]
    out.write_h5ad(a.out)

    lib = np.asarray(out.X.sum(axis=1)).ravel()
    m = np.asarray(out.X.mean(axis=0)).ravel()
    print(f"[example pool] {out.n_obs:,} cells x {out.n_vars:,} genes -> {a.out}")
    print(f"[example pool] median library {np.median(lib):.0f} UMI; "
          f"gene means span {m.min():.2f}-{m.max():.1f} "
          f"({m.max() / max(m.min(), 1e-9):.0f}x) -- heavy-tailed, which is the point")


if __name__ == "__main__":
    main()
