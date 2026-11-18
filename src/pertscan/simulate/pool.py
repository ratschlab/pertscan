"""Loading and checking a control-cell pool.

The simulator needs RAW INTEGER COUNTS in ``.X`` -- binomial thinning is defined on counts, not
on normalised values. Preprocessing happens downstream, inside the analysis, exactly as it does
for real data, so the planted effect passes through normalisation the way a real one does.
"""
from __future__ import annotations

import hashlib
import os

import anndata as ad
import numpy as np
import scipy.sparse as sp


def check_count_pool(X):
    """Assert the matrix is raw integer counts in canonical CSR.

    Canonical form is not cosmetic: ``thin_counts`` draws one binomial per nonzero in
    ``indices`` order, so duplicate or unsorted indices change which draw lands on which gene.
    This raises rather than silently canonicalising, because canonicalising would change results
    for exactly the inputs already in flight.
    """
    if X.data.size and not np.allclose(X.data, np.round(X.data)):
        raise ValueError("pool .X is not integer counts -- binomial thinning needs raw UMIs, "
                         "not normalised values")
    if not (X.has_sorted_indices and X.has_canonical_format):
        raise ValueError("pool .X is not canonical CSR; call X.sum_duplicates() and "
                         "X.sort_indices() before simulating (not done implicitly, because it "
                         "would change results for matrices already in use)")
    return X


def pool_fingerprint(X, obs_names, var_names):
    """Digest of the exact pool, recorded in meta so a diverged run is diagnosable afterwards."""
    h = hashlib.blake2b(digest_size=8)
    h.update(repr(X.shape).encode())
    h.update("\x1f".join(map(str, obs_names)).encode())
    h.update("\x1f".join(map(str, var_names)).encode())
    for arr in (X.indptr, X.indices, X.data):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def load_control_pool(pool, verbose=True):
    """Read a control pool from a path or accept an AnnData; return it with CSR int32 ``.X``."""
    a = ad.read_h5ad(pool) if isinstance(pool, (str, os.PathLike)) else pool
    X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    X.sort_indices()
    check_count_pool(X)
    a = a.copy()
    a.X = X.astype(np.int32)
    if verbose:
        print(f"[pertscan simulate] pool: {a.n_obs:,} cells x {a.n_vars:,} genes, "
              f"{a.X.nnz / max(a.n_obs, 1):.0f} nonzero genes/cell", flush=True)
    return a
