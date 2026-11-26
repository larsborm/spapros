"""Wilcoxon marker scores for :func:`spapros.selection.selection_methods.marker_scores`.

Replaces the earlier ``sc.tl.rank_genes_groups(method="wilcoxon")`` call and gives bitwise the same scores (checked in
``tests/selection/test_matches_original.py`` against scanpy). spapros only uses the z-scores (no tie correction,
stored by scanpy as float32). Average ranks are half-integers and their sums are exact in float64, so computing the
rank sums from the sparse non-zeros and applying scanpy's z-score expression gives the same scores, without densifying,
without copying the AnnData, and without computing p-values, BH correction, means/variances and fold changes that
spapros discards.
"""

import numpy as np
import pandas as pd
from scipy import sparse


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


def _as_categorical(adata, obs_key) -> pd.Categorical:
    """The categorical scanpy's rank_genes_groups works on (it converts string columns with anndata itself)."""
    col = adata.obs[obs_key]
    if not isinstance(col.dtype, pd.CategoricalDtype):
        # Same conversion (and category order, e.g. natural sort) as scanpy, done with anndata's own function on a copy
        df = pd.DataFrame({obs_key: col.to_numpy()}, index=col.index)
        adata.strings_to_categoricals(df)
        col = df[obs_key]
        if not isinstance(col.dtype, pd.CategoricalDtype):
            raise ValueError(f"adata.obs['{obs_key}'] must be categorical or contain strings that repeat.")
    return col.array


def wilcoxon_scores(adata, obs_key: str, groups="all", reference: str = "rest") -> pd.DataFrame:
    """Wilcoxon z-scores as ``sc.tl.rank_genes_groups(..., method="wilcoxon", use_raw=False)`` stores them.

    Returns a DataFrame with genes (``adata.var.index``) as index and groups as columns. ``reference`` is "rest" or the
    name of one group.
    """
    cat = _as_categorical(adata, obs_key)
    categories = list(cat.categories)
    if isinstance(groups, str) and groups == "all":
        groups_order = categories
    else:
        groups_order = [groups] if isinstance(groups, str) else list(groups)
        missing = [g for g in groups_order if g not in categories]
        if missing:
            raise ValueError(f"groups {missing} are not in adata.obs['{obs_key}'] (categories: {categories}).")
    if reference != "rest" and reference not in categories:
        raise ValueError(f"reference {reference!r} must be 'rest' or one of the categories {categories}.")
    tested = [g for g in groups_order if g != reference]

    cell_codes = np.asarray(cat.codes)  # -1 for missing values
    n_per_category = np.bincount(cell_codes[cell_codes >= 0], minlength=len(categories))
    cat_index = {c: k for k, c in enumerate(categories)}
    too_small = [g for g in tested + ([reference] if reference != "rest" else []) if n_per_category[cat_index[g]] < 2]
    if too_small:
        raise ValueError(f"Could not calculate statistics for groups {too_small} since they only contain one sample.")

    X = adata.X
    if not sparse.issparse(X):
        X = np.asarray(X)
    if reference == "rest":
        group_of_category = np.full(len(categories) + 1, -1, dtype=np.int64)  # last entry: missing values
        for k, g in enumerate(tested):
            group_of_category[cat_index[g]] = k
        scores = wilcoxon_rest_scores(X, group_of_category[cell_codes], len(tested))
    else:
        # each group against the reference group, ranked on the cells of both groups only
        ref_cells = cell_codes == cat_index[reference]
        scores = np.zeros((len(tested), X.shape[1]), dtype=np.float32)
        for k, g in enumerate(tested):
            group_cells = cell_codes == cat_index[g]
            rows = np.flatnonzero(group_cells | ref_cells)
            codes = np.where(group_cells[rows], 0, -1)
            scores[k] = wilcoxon_rest_scores(X[rows], codes, 1)[0]
    return pd.DataFrame(scores.T, index=adata.var.index, columns=[str(g) for g in tested])
