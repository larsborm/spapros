"""Bit-identical, faster implementations of the forest training/evaluation inner loops.

Used by :func:`spapros.evaluation.evaluation.single_forest_classifications`. Set the environment variable
``SPAPROS_FAST=0`` to fall back to the original implementation (e.g. to verify identical outputs).

What changes (none of it alters results):
  * ``uniform_samples``: positional indexing instead of repeated AnnData name-based subsetting (the original
    subsets ``a[all_obs, :]`` once per cell type). Same RNG calls in the same order -> same rows.
  * Training: one persistent thread pool instead of a joblib/loky process pool per tree. sklearn's tree builder
    releases the GIL, so threads scale and nothing is pickled. Several tree indices are kept in flight so that
    secondary forests (few cell types) still use all cores. Every tree keeps its own integer ``random_state``.
    The float32 CSC matrix that sklearn converts to internally is built once per tree index and shared.
  * Evaluation: cell types are integer-coded once; F1 and specificities come from integer counts instead of
    ``classification_report`` + per-celltype string comparisons + ``DataFrame.loc`` writes.
Not changed: sparse input to sklearn (dense input gives different trees: the sparse splitter accumulates class
weights in a different order), global ``np.random.seed`` sampling, tree hyperparameters, sorting.
"""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse
from sklearn import tree
from sklearn.metrics import classification_report

ENABLED = os.environ.get("SPAPROS_FAST", "1") != "0"


# --------------------------------------------------------------------------------------------------------------------
# Macro F1 (closed form, verified against the installed sklearn at first use)
# --------------------------------------------------------------------------------------------------------------------
def _macro_f1_from_bool(y_is_ct: np.ndarray, pred_is_ct: np.ndarray) -> float:
    """``classification_report(y, pred, output_dict=True)['macro avg']['f1-score']`` for labels {ct, 'other'}.

    sklearn >= 1.3 computes per-class F = 2*tp / (true + pred) and averages over the labels present in y_true or
    y_pred.
    """
    n = y_is_ct.size
    tp1 = np.count_nonzero(y_is_ct & pred_is_ct)
    true1 = np.count_nonzero(y_is_ct)
    pred1 = np.count_nonzero(pred_is_ct)
    tp = np.array([n - true1 - pred1 + tp1, tp1], dtype=np.int64)
    true = np.array([n - true1, true1], dtype=np.int64)
    pred = np.array([n - pred1, pred1], dtype=np.int64)
    present = (true + pred) > 0
    f = (2.0 * tp[present].astype(np.float64)) / (
        1.0 * true[present].astype(np.float64) + pred[present].astype(np.float64)
    )
    return float(np.mean(f))


_F1_OK: Optional[bool] = None


def _f1_closed_form_matches_sklearn(n_cases: int = 400, seed: int = 0) -> bool:
    global _F1_OK
    if _F1_OK is not None:
        return _F1_OK
    import warnings

    rng = np.random.default_rng(seed)
    ok = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n_cases):
            n = int(rng.integers(2, 3000))
            y = rng.random(n) < rng.random()
            y[0], y[-1] = True, False
            pred = np.where(rng.random(n) < rng.random() * 0.5, ~y, y)
            if i % 10 == 0:
                pred[:] = False
            elif i % 10 == 1:
                pred[:] = True
            ref = classification_report(np.where(y, "A", "other"), np.where(pred, "A", "other"), output_dict=True)[
                "macro avg"
            ]["f1-score"]
            if np.float64(ref).tobytes() != np.float64(_macro_f1_from_bool(y, pred)).tobytes():
                ok = False
                break
    _F1_OK = ok
    return ok


# --------------------------------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------------------------------
def can_use_fast_path(adata, celltypes: List[Any]) -> bool:
    return ENABLED and adata.obs_names.is_unique and not any(str(ct) == "other" for ct in celltypes)


def uniform_samples_fast(adata, ct_key: str, set_key: str, subsample: int, seed: int, celltypes):
    """Same output as :func:`spapros.evaluation.evaluation.uniform_samples` (requires unique obs_names)."""
    set_pos = np.flatnonzero(adata.obs[set_key].to_numpy(dtype=bool))
    ct_col = adata.obs[ct_key]
    ct_vals = ct_col.to_numpy()[set_pos]
    if isinstance(celltypes, str) and celltypes == "all":
        celltypes = list(ct_col.iloc[set_pos].unique())
    sel = []
    for ct in celltypes:
        ct_pos = set_pos[ct_vals == ct]
        n_obs = len(ct_pos)
        np.random.seed(seed=seed)
        if n_obs > subsample:
            obs = np.random.choice(n_obs, subsample, replace=False)
        else:
            obs = np.random.choice(n_obs, subsample, replace=True)
        sel.append(ct_pos[obs])
    rows = np.concatenate(sel) if sel else np.array([], dtype=np.int64)

    X = adata.X[rows] if issparse(adata.X) else csr_matrix(adata.X[rows])
    cts = ct_col.values[rows]
    cts_np = np.asarray(cts)
    y = {ct: np.where(cts_np == ct, ct, "other") for ct in celltypes}
    return X, y, cts


def _csc32(X):
    """What sklearn's ``check_array(X, dtype=float32, accept_sparse='csc')`` + ``sort_indices()`` produce."""
    Xc = X.astype(np.float32).tocsc()
    Xc.sort_indices()
    return Xc


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------
def _fit_one(ct, X_csc, X_csr, y, seed, max_depth, mask):
    clf = tree.DecisionTreeClassifier(
        criterion="gini", splitter="best", max_depth=max_depth, random_state=seed, class_weight="balanced"
    )
    if mask is None:
        return clf.fit(X_csc, y)
    elif np.sum(mask) > 0:
        return clf.fit(X_csr[mask, :], y[mask])
    return clf


def train_forest(
    a,
    ct_key: str,
    celltypes: List[Any],
    ref_celltypes: List[Any],
    seeds: np.ndarray,
    subsample: int,
    max_depth: int,
    ct_spec_ref: Optional[Dict[str, List[str]]],
    get_reference_masks,
    n_jobs: int,
    on_tree_done=None,
) -> Dict[Any, list]:
    n_trees = len(seeds)
    ct_trees: Dict[Any, list] = {ct: [None] * n_trees for ct in celltypes}
    n_jobs = max(1, int(n_jobs))
    if ct_spec_ref is not None:
        n_active = sum(1 for ct in celltypes if len(ct_spec_ref.get(ct, [])) > 0) or 1
    else:
        n_active = max(1, len(celltypes))
    max_inflight = max(2, -(-2 * n_jobs // n_active))  # enough tree indices in flight to keep all threads busy

    pending: deque = deque()

    def collect_oldest():
        i, futs = pending.popleft()
        for ct, fut in futs:
            ct_trees[ct][i] = fut.result()
        if on_tree_done is not None:
            on_tree_done()

    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        for i in range(n_trees):
            # sampling uses the global numpy RNG -> stays sequential in the main thread
            X_train, y_train, cts_train = uniform_samples_fast(
                a, ct_key, set_key="train_set", subsample=subsample, seed=seeds[i], celltypes=ref_celltypes
            )
            masks = get_reference_masks(cts_train, ct_spec_ref) if ct_spec_ref is not None else None
            X_csc = _csc32(X_train) if masks is None else None
            futs = [
                (
                    ct,
                    ex.submit(
                        _fit_one,
                        ct,
                        X_csc,
                        X_train,
                        y_train[ct],
                        seeds[i],
                        max_depth,
                        None if masks is None else masks[ct],
                    ),
                )
                for ct in celltypes
            ]
            pending.append((i, futs))
            while len(pending) > max_inflight:
                collect_oldest()
        while pending:
            collect_oldest()
    return ct_trees


# --------------------------------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------------------------------
def evaluate_forest(
    n_trees: int,
    celltypes: List[Any],
    ref_celltypes: List[Any],
    ct_trees: Dict[Any, list],
    X_test,
    y_test: Dict[Any, np.ndarray],
    cts_test,
    masks: Optional[Dict[Any, np.ndarray]],
    n_jobs: int,
):
    """Same outputs as ``pool_eval_ct_tree_helper(parallelize(eval_ct_tree_helper, ...))``."""
    use_closed_form = _f1_closed_form_matches_sklearn()
    ref_index = {c: k for k, c in enumerate(ref_celltypes)}
    codes_all = np.fromiter((ref_index.get(c, -1) for c in np.asarray(cts_test)), dtype=np.int64, count=len(cts_test))
    n_ref = len(ref_celltypes)
    X_test = X_test.astype(np.float32).tocsr() if X_test.dtype != np.float32 else X_test  # sklearn casts anyway
    sub = {}
    for ct in celltypes:
        if masks is None:
            sub[ct] = (X_test, codes_all, y_test[ct])
        elif np.sum(masks[ct]) > 0:
            sub[ct] = (X_test[masks[ct], :], codes_all[masks[ct]], y_test[ct][masks[ct]])
    tot = {ct: np.bincount(c[c >= 0], minlength=n_ref) for ct, (_, c, _) in sub.items()}

    def eval_tree(i):
        f1_col = np.full(len(celltypes), np.nan)
        spec_cols = {}
        for r, ct in enumerate(celltypes):
            if ct not in sub:
                continue
            X, c, y = sub[ct]
            prediction = ct_trees[ct][i].predict(X)
            pred_is_ct = prediction == ct
            y_is_ct = c == ref_index[ct]
            if use_closed_form:
                f1_col[r] = _macro_f1_from_bool(y_is_ct, pred_is_ct)
            else:
                f1_col[r] = classification_report(y, prediction, output_dict=True)["macro avg"]["f1-score"]
            correct = pred_is_ct == y_is_ct
            ok = np.bincount(c[(c >= 0) & correct], minlength=n_ref)
            t = tot[ct]
            col = np.full(n_ref, np.nan)
            has = t > 0
            has[ref_index[ct]] = False
            col[has] = ok[has] / t[has]  # int64 / int64 -> float64, as np.sum(...) / np.sum(...) in the original
            spec_cols[ct] = col
        return f1_col, spec_cols

    with ThreadPoolExecutor(max_workers=max(1, int(n_jobs))) as ex:
        results = list(ex.map(eval_tree, range(n_trees)))

    tree_names = [str(i) for i in range(n_trees)]
    f1 = np.column_stack([r[0] for r in results]) if results else np.empty((len(celltypes), 0))
    summary_metric = pd.DataFrame(f1, index=celltypes, columns=tree_names, dtype="float64")
    specificities = {}
    for ct in celltypes:
        arr = np.full((n_ref, n_trees), np.nan)
        for i, (_, sc) in enumerate(results):
            if ct in sc:
                arr[:, i] = sc[ct]
        specificities[ct] = pd.DataFrame(arr, index=ref_celltypes, columns=tree_names, dtype="float64")
    return summary_metric, specificities
