"""Bit-identical, faster replacement for the scanpy Wilcoxon call in :func:`spapros.selection.selection_methods.marker_scores`.

spapros only uses the Wilcoxon z-scores (``reference="rest"``, no tie correction, stored by scanpy as float32).
Average ranks are half-integers and their sums are exact in float64, so computing the rank sums from the sparse
non-zeros and applying scanpy's z-score expression gives bitwise the same scores, without densifying, without
copying the AnnData, and without computing p-values, BH correction, means/variances and fold changes that spapros
discards. Set ``SPAPROS_FAST=0`` to use scanpy instead. Falls back to scanpy whenever the inputs fall outside the
cases verified here (non-categorical/non-string groups, non-unique var names, reference != "rest", ...).
"""

import os

import numpy as np
import pandas as pd
from scipy import sparse

ENABLED = os.environ.get("SPAPROS_FAST", "1") != "0"


def rank_sums_sparse(X, codes, n_groups):
    """Exact Wilcoxon rank sums per (group, gene).

    X: (n_cells, n_genes) scipy sparse or dense array. codes: int array (n_cells,), group code per
    cell, -1 = belongs to no tested group (still part of the ranking). Returns float64 (n_groups, n_genes).
    """
    n_cells, n_genes = X.shape
    if sparse.issparse(X):
        Xc = sparse.csc_matrix(X, copy=True)
        Xc.sum_duplicates()
        Xc.eliminate_zeros()
        indptr, rows, vals = Xc.indptr, Xc.indices, Xc.data
    else:
        Xd = np.asarray(X)
        nz = Xd != 0
        cols_nz, rows = np.nonzero(nz.T)
        vals = Xd[rows, cols_nz]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(cols_nz, minlength=n_genes))])
    nnz_col = np.diff(indptr)
    col = np.repeat(np.arange(n_genes), nnz_col)

    # sort non-zeros by (gene, value). Order among equal values is irrelevant (they share a rank).
    if vals.dtype == np.float32:
        # order-preserving float32 -> uint32 bit trick, packed with the gene index into one uint64 key
        b = vals.view(np.uint32)
        b = np.where(b & np.uint32(0x80000000), ~b, b | np.uint32(0x80000000)).astype(np.uint64)
        order = np.argsort((col.astype(np.uint64) << np.uint64(32)) | b)
    else:
        order = np.lexsort((vals, col))
    v, c, r = vals[order], col[order], rows[order]
    pos = np.arange(v.size) - indptr[c]  # 0-based position among the gene's non-zeros

    n_neg = np.bincount(c[v < 0], minlength=n_genes)
    n_zero = n_cells - nnz_col
    # 1-based rank if there were no ties: zeros sit between negatives and positives
    base = pos + 1 + np.where(pos < n_neg[c], 0, n_zero[c])

    # average over runs of equal values within a gene (runs never straddle the zero block)
    new_run = np.ones(v.size, dtype=bool)
    if v.size > 1:
        new_run[1:] = (c[1:] != c[:-1]) | (v[1:] != v[:-1])
    run_id = np.cumsum(new_run) - 1
    starts = np.flatnonzero(new_run)
    ends = np.append(starts[1:], v.size) - 1
    rank = 0.5 * (base[starts] + base[ends])[run_id]  # half-integers, exact

    zero_rank = n_neg + 0.5 * (n_zero + 1)  # average rank of the zero block, per gene

    g = codes[r]
    keep = g >= 0
    flat = g[keep] * n_genes + c[keep]
    nz_sum = np.bincount(flat, weights=rank[keep], minlength=n_groups * n_genes).reshape(n_groups, n_genes)
    nz_cnt = np.bincount(flat, minlength=n_groups * n_genes).reshape(n_groups, n_genes)
    n_in_group = np.bincount(codes[codes >= 0], minlength=n_groups)
    zeros_in_group = n_in_group[:, None] - nz_cnt
    return nz_sum + zeros_in_group * zero_rank[None, :], n_in_group


def wilcoxon_rest_scores(X, codes, n_groups):
    """z-scores (float32, shape n_groups x n_genes) exactly as scanpy's wilcoxon with reference='rest',
    tie_correct=False."""
    ranksum, n_in_group = rank_sums_sparse(X, codes, n_groups)
    n_cells = X.shape[0]
    out = np.zeros((n_groups, X.shape[1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        for gi in range(n_groups):
            n_active = int(n_in_group[gi])
            coef = 1
            std_dev = np.sqrt(coef * n_active * (n_cells - n_active) * (n_cells + 1) / 12.0)
            s = (ranksum[gi, :] - (n_active * (n_cells + 1) / 2.0)) / std_dev
            s[np.isnan(s)] = 0
            out[gi] = s
    return out.astype(np.float32)


def marker_scores_fast(adata, obs_key, groups, reference):
    """Returns the DataFrame that ``marker_scores`` would return, or None if the fast path does not apply."""
    if not ENABLED or not isinstance(reference, str):
        return None
    if reference != "rest" or not adata.var_names.is_unique:
        return None
    col = adata.obs[obs_key]
    if isinstance(col.dtype, pd.CategoricalDtype):
        cat = col.array
    elif col.dtype == object or pd.api.types.is_string_dtype(col.dtype):
        if not all(isinstance(v, str) for v in col.unique()):
            return None
        cat = pd.Categorical(col.to_numpy())  # what scanpy's sanitize_anndata does (sorted categories)
    else:
        return None
    categories = list(cat.categories)
    if isinstance(groups, str):
        if groups != "all":
            return None
        groups_order = categories
    else:
        groups_order = list(groups)
        if not groups_order or not all(isinstance(g, str) for g in groups_order):
            return None
        if any(g not in categories for g in groups_order):
            return None
    if not all(isinstance(g, str) for g in groups_order):
        return None
    counts = pd.Series(np.asarray(cat)).value_counts()
    if any(counts.get(g, 0) < 2 for g in groups_order):
        return None  # scanpy raises here; let it do so
    vals = np.asarray(cat)
    codes = np.full(vals.shape[0], -1, dtype=np.int64)
    for k, g in enumerate(groups_order):
        codes[vals == g] = k
    X = adata.X
    if not (sparse.issparse(X) or isinstance(X, np.ndarray)):
        return None
    scores = wilcoxon_rest_scores(X, codes, len(groups_order))
    return pd.DataFrame(scores.T, index=adata.var.index, columns=[str(g) for g in groups_order])
