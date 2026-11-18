"""Load an h5ad into a dense log-normalized matrix + aligned cell-type / perturbation labels.

Filtering and normalization: drop invalid/combinatorial perturbations, keep the requested
partition levels (and perturbations), apply the two cell-count filters, and turn raw counts
into ``normalize_total`` + ``log1p`` expression.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import scanpy as sc

from . import strata as _strata
import scipy.sparse as sp

INVALID_PERTS = {"NaN", "unassigned", "multiple", "nan", "None"}


def _to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def _compute_keep_mask(obs, ct_col, pert_col, ctrl, cts, perts, min_global, min_per_ct):
    """Boolean cell mask for all label-based filters (no ``.X`` needed).

    Replicates the in-memory path's filter *sequence* purely from ``obs``. It drops invalid
    and combinatorial perts, takes the cell-type subset and the optional perturbation
    allowlist, then applies the global and the per-CT min-cell filters (control exempt). The
    matrix can then be read once (backed) for exactly the surviving cells rather than copied
    at full size.
    """
    pert_str = obs[pert_col].astype(str)
    ct_str = obs[ct_col].astype(str)
    keep = (obs[pert_col].notna().values
            & ~pert_str.isin(INVALID_PERTS).values
            & ~pert_str.str.contains(r"\+", na=False).values)
    if cts not in (None, "all", ["all"]):
        keep &= ct_str.isin([str(c) for c in cts]).values
    if perts not in (None, "all", ["all"]):
        allow = {str(p) for p in perts} | {ctrl}
        keep &= pert_str.isin(allow).values
    if min_global:
        vc = pert_str[keep].value_counts()
        keep_perts = set(vc[vc >= min_global].index) | {ctrl}
        keep &= pert_str.isin(keep_perts).values
    if min_per_ct:
        pert_vals = pert_str.values
        for ct_name in pd.unique(ct_str.values[keep]):
            pos = np.where(keep & (ct_str.values == ct_name))[0]
            counts = pd.Series(pert_vals[pos]).value_counts()
            drop = set(counts[counts < min_per_ct].index) - {ctrl}
            if drop:
                keep[pos[np.isin(pert_vals[pos], list(drop))]] = False
    return keep


def _extract_backed_sparse(path, ct_col, pert_col, control, cts, perts,
                           min_global, min_per_ct, already_normalized, verbose,
                           strata_col=None):
    """Memory-lean loader for ``low_memory`` mode: backed read + single row-materialize.

    Opens the h5ad in backed mode (``.X`` stays on disk), computes the keep-mask from
    ``obs`` alone, then reads *only* the surviving rows into a CSR matrix. Peak memory is
    therefore ~one filtered matrix, not the ~2x of an in-memory subset-and-copy.
    """
    import anndata as ad
    if not already_normalized:
        raise ValueError(
            "low_memory mode reads the matrix in backed mode and cannot run "
            "normalize_total/log1p (which need a full in-memory pass). Pre-normalize the "
            "data and pass already_normalized=True.")
    ctrl = str(control)
    adata = ad.read_h5ad(path, backed="r")
    keep = _compute_keep_mask(adata.obs, ct_col, pert_col, ctrl, cts, perts,
                              min_global, min_per_ct)
    if verbose:
        print(f"[pertscan] low_memory backed load: {int(keep.sum())}/{adata.n_obs} cells "
              f"pass filters; reading kept rows ...", flush=True)
    sub = adata[keep].to_memory()
    X = sub.X
    X = X if sp.issparse(X) else sp.csr_matrix(X)
    X = X.astype(np.float32)
    X = X.tocsr() if not sp.isspmatrix_csr(X) else X
    gene_names = np.asarray(sub.var_names)
    ct = sub.obs[ct_col].astype(str).values.copy()
    pert = sub.obs[pert_col].astype(str).values.copy()
    strata = _strata.build(sub.obs, strata_col)
    if verbose:
        dens = X.nnz / (X.shape[0] * X.shape[1]) if X.shape[0] else 0.0
        print(f"[pertscan] X: {X.shape[0]} cells x {X.shape[1]} genes "
              f"(sparse, {dens:.2f} dense); {len(set(pert) - {ctrl})} "
              f"non-control perturbation(s)", flush=True)
    return X, gene_names, ct, pert, strata


def looks_lognormalized(adata, sample=50_000):
    """Heuristic: log-normalized ``.X`` has a small max (<~15); raw counts are large."""
    X = adata.X
    Xs = X[: min(sample, X.shape[0])]
    Xs = _to_dense(Xs)
    return float(np.nanmax(Xs)) < 15.0 if Xs.size else True


def extract_normalized_counts(
    adata,
    cell_type_column,
    perturbation_column,
    control_condition,
    cell_types_of_interest=None,
    perturbations=None,
    min_cells_per_perturbation=40,
    min_cells_per_pert_per_ct=40,
    already_normalized=False,
    target_sum=1e4,
    keep_sparse=False,
    strata_column=None,
    verbose=True,
):
    """Filter, (log-)normalize, and return arrays for the permutation test.

    Parameters
    ----------
    keep_sparse : bool
        If True, return ``X`` as a ``float32`` CSR matrix instead of a dense array. The
        ``low_memory`` run mode uses it so that a high-cell / high-density matrix (whose dense
        ``X + X2`` would exceed RAM) stays sparse and shareable across threads.

    Returns
    -------
    X : ndarray or csr_matrix (n_cells, n_genes) float32  -- log-normalized expression
    gene_names : ndarray (n_genes,)
    ct : ndarray (n_cells,)   -- cell-type label per cell
    pert : ndarray (n_cells,) -- perturbation label per cell (control kept)
    strata : ndarray (n_cells,) or None -- ``strata_column`` per cell, for restricted
        permutation; None when ``strata_column`` is not given
    """
    # low_memory + an h5ad path -> backed read, materialize only kept rows (no 2x copy)
    if keep_sparse and isinstance(adata, (str, os.PathLike)):
        return _extract_backed_sparse(
            adata, cell_type_column, perturbation_column, control_condition,
            cell_types_of_interest, perturbations, min_cells_per_perturbation,
            min_cells_per_pert_per_ct, already_normalized, verbose,
            strata_col=strata_column)
    if isinstance(adata, (str, os.PathLike)):
        import anndata as ad
        adata = ad.read_h5ad(adata)

    ctrl = str(control_condition)
    obs = adata.obs
    pert_str = obs[perturbation_column].astype(str)

    # 1) drop invalid / combinatorial perturbations (control always kept)
    valid = (
        obs[perturbation_column].notna().values
        & ~pert_str.isin(INVALID_PERTS).values
        & ~pert_str.str.contains(r"\+", na=False).values
    )
    adata = adata[valid]

    # 2) subset to cell types of interest
    if cell_types_of_interest not in (None, "all", ["all"]):
        cts = [str(c) for c in cell_types_of_interest]
        adata = adata[adata.obs[cell_type_column].astype(str).isin(cts).values]

    # 2b) optional explicit perturbation allowlist (control always kept)
    if perturbations not in (None, "all", ["all"]):
        allow = {str(p) for p in perturbations} | {ctrl}
        adata = adata[adata.obs[perturbation_column].astype(str).isin(allow).values]
    adata = adata.copy()

    # 3) global min-cells-per-perturbation filter (control exempt)
    if min_cells_per_perturbation:
        vc = adata.obs[perturbation_column].astype(str).value_counts()
        keep_perts = set(vc[vc >= min_cells_per_perturbation].index) | {ctrl}
        keep = adata.obs[perturbation_column].astype(str).isin(keep_perts).values
        adata = adata[keep].copy()

    # 4) (log-)normalize — guarded so we never double-normalize
    raw_max = float(np.nanmax(_to_dense(adata.X[: min(50_000, adata.n_obs)]))) if adata.n_obs else 0.0
    if not already_normalized:
        if raw_max < 15.0:
            warnings.warn(
                f"[pertscan] already_normalized=False but data max is {raw_max:.2f} "
                "(< 15) — the matrix may already be log-normalized. If so, set "
                "already_normalized=true to avoid double-normalizing.",
                stacklevel=2,
            )
        sc.pp.normalize_total(adata, target_sum=target_sum)
        sc.pp.log1p(adata)

    if keep_sparse and sp.issparse(adata.X):
        X = adata.X.astype(np.float32)
        X = X.tocsr() if not sp.isspmatrix_csr(X) else X
    else:
        X = _to_dense(adata.X).astype(np.float32)
    gene_names = np.asarray(adata.var_names)
    ct = adata.obs[cell_type_column].astype(str).values.copy()
    pert = adata.obs[perturbation_column].astype(str).values.copy()
    strata = _strata.build(adata.obs, strata_column)

    # 5) per-(ct, pert) min-cells filter (control exempt within each CT)
    if min_cells_per_pert_per_ct:
        keep_mask = np.ones(len(pert), dtype=bool)
        for ct_name in np.unique(ct):
            ct_pos = np.where(ct == ct_name)[0]
            counts = pd.Series(pert[ct_pos]).value_counts()
            drop_perts = set(counts[counts < min_cells_per_pert_per_ct].index) - {ctrl}
            if drop_perts:
                drop_local = np.isin(pert[ct_pos], list(drop_perts))
                keep_mask[ct_pos[drop_local]] = False
        X, ct, pert = X[keep_mask], ct[keep_mask], pert[keep_mask]
        if strata is not None:
            strata = strata[keep_mask]

    if verbose:
        print(
            f"[pertscan] X: {X.shape[0]} cells x {X.shape[1]} genes; "
            f"{len(np.unique(ct))} cell type(s); "
            f"{len(set(pert) - {ctrl})} non-control perturbation(s)",
            flush=True,
        )
    return X, gene_names, ct, pert, strata
