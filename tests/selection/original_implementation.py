"""The forest and marker score code of spapros 0.1.6, before it was replaced by spapros/evaluation/_forest.py and
spapros/selection/_wilcoxon.py.

Only used by test_matches_original.py to check that the current code gives bitwise the same results. The functions
below the line are copied unchanged from spapros/evaluation/evaluation.py and spapros/selection/selection_methods.py
(except that they live in this module); the wrappers at the top give them the signatures of the current code.
"""

import gc
from typing import Any, Dict, Iterable, List, Literal, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_matrix, issparse
from sklearn import tree
from sklearn.metrics import classification_report

from spapros.util.mp_util import Signal, SigQueue, parallelize


def train_forest(
    a,
    ct_key,
    celltypes,
    ref_celltypes,
    seeds,
    subsample,
    max_depth,
    ct_spec_ref,
    get_reference_masks,
    n_jobs,
    on_tree_done=None,
):
    """The training loop of the original single_forest_classifications (one process pool per tree index)."""
    ct_trees: Dict[str, list] = {ct: [] for ct in celltypes}
    for i in range(len(seeds)):
        X_train, y_train, cts_train = uniform_samples(
            a, ct_key, set_key="train_set", subsample=subsample, seed=seeds[i], celltypes=ref_celltypes
        )
        masks = get_reference_masks(cts_train, ct_spec_ref) if ct_spec_ref is not None else None
        ct_trees_i = parallelize(
            callback=train_ct_tree_helper,
            collection=celltypes,
            n_jobs=n_jobs,
            backend="loky",
            extractor=pool_train_ct_tree_helper,
            show_progress_bar=False,
        )(X_train=X_train, y_train=y_train, seed=seeds[i], max_depth=max_depth, masks=masks)
        for ct in celltypes:
            ct_trees[ct].append(ct_trees_i[ct])
        if on_tree_done is not None:
            on_tree_done()
        del X_train, y_train, cts_train
        gc.collect()
    return ct_trees


def evaluate_forest(n_trees, celltypes, ref_celltypes, ct_trees, X_test, y_test, cts_test, masks, n_jobs):
    """The evaluation step of the original single_forest_classifications."""
    return parallelize(
        callback=eval_ct_tree_helper,
        collection=[i for i in range(n_trees)],
        n_jobs=n_jobs,
        backend="loky",
        extractor=pool_eval_ct_tree_helper,
        show_progress_bar=False,
        desc="Evaluate trees",
    )(
        celltypes=celltypes,
        ref_celltypes=ref_celltypes,
        ct_trees=ct_trees,
        X_test=X_test,
        y_test=y_test,
        cts_test=cts_test,
        masks=masks,
    )


# ----------------------------------------------------------------------------------------------------------------------
# Unchanged copies of the original functions
# ----------------------------------------------------------------------------------------------------------------------


def uniform_samples(
    adata: sc.AnnData,
    ct_key: str,
    set_key: str = "train_set",
    subsample: int = 500,
    seed: int = 2020,
    celltypes: Union[List[str], str] = "all",
) -> Tuple[np.ndarray, Dict[str, np.ndarray], list]:
    """Subsample `subsample` cells per celltype.

    If the number of cells of a celltype is lower we're oversampling that celltype.

    Args:
        adata:
            An already preprocessed annotated data matrix. Typically we use log normalised data.
        ct_key:
            Column of `adata.obs` with cell type annotation.
        set_key:
            Column of `adata.obs` with indicating the train set.
        subsample:
            Number of random choices.
        seed:
            Random number seed.
        celltypes:
            List of celltypes to consider or `all`.
    """
    a = adata[adata.obs[set_key], :]
    if celltypes == "all":
        celltypes = list(a.obs[ct_key].unique())
    # Get subsample for each celltype
    all_obs = []
    for ct in celltypes:
        df = a.obs.loc[a.obs[ct_key] == ct]
        n_obs = len(df)
        np.random.seed(seed=seed)
        if n_obs > subsample:
            obs = np.random.choice(n_obs, subsample, replace=False)
            all_obs += list(df.iloc[obs].index.values)
        else:
            obs = np.random.choice(n_obs, subsample, replace=True)
            all_obs += list(df.iloc[obs].index.values)

    # Make sure that X is a sparse matrix
    if not issparse(a.X):
        X = csr_matrix(a[all_obs, :].X)
    else:
        X = a[all_obs, :].X.copy()
    y = {}
    for ct in celltypes:
        y[ct] = np.where(a[all_obs, :].obs[ct_key] == ct, ct, "other")

    cts = a[all_obs].obs[ct_key].values

    return X, y, cts


def train_ct_tree_helper(
    celltypes: List[str],
    X_train: Any,
    y_train: Any,
    seed: int,
    max_depth: int = 3,
    masks: Dict[str, bool] = None,
    queue: SigQueue = None,
):
    """Train decision trees parallelized over celltypes.

    Args:
        celltypes:
            List of celltypes to consider.
        X_train:
        y_train:
        seed:
            Random number seed.
        max_depth:
        masks:
        queue:

    TODO: Write docstring
    """
    ct_trees = {}
    for ct in celltypes:
        ct_trees[ct] = tree.DecisionTreeClassifier(
            criterion="gini", splitter="best", max_depth=max_depth, random_state=seed, class_weight="balanced"  # 3,
        )
        if masks is None:
            ct_trees[ct] = ct_trees[ct].fit(X_train, y_train[ct])
        elif np.sum(masks[ct]) > 0:
            ct_trees[ct] = ct_trees[ct].fit(X_train[masks[ct], :], y_train[ct][masks[ct]])

        if queue is not None:
            queue.put(Signal.UPDATE)

    if queue is not None:
        queue.put(Signal.FINISH)

    return ct_trees


def pool_train_ct_tree_helper(ct_trees_dicts: Sequence[Any]) -> Any:
    """Combine list of dictonaries to one dict.

    Args:
        ct_trees_dicts:

    TODO: Write docstring
    """
    tmp = [ct for trees_dict in ct_trees_dicts for ct in trees_dict]
    if len(set(tmp)) < len(tmp):
        raise ValueError("Multiple trees for the same celltype are in the results of the parallelized execution")
    ct_trees = {ct: tree for ct_trees_dict in ct_trees_dicts for ct, tree in ct_trees_dict.items()}
    return ct_trees


def eval_ct_tree_helper(
    ixs: List[int],
    celltypes: List[str],
    ref_celltypes: List[str],
    ct_trees: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cts_test: List[str],
    masks: Dict[str, bool] = None,
    queue: SigQueue = None,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    TODO: Write docstring

    Args:
        ixs:
        celltypes:
        ref_celltypes:
        ct_trees:
        X_test:
        y_test:
        cts_test:
        masks:
        queue:

    Returns
        f1_scores:
    """
    tree_names = [str(i) for i in ixs]
    summary_metric = pd.DataFrame(index=celltypes, columns=tree_names, dtype="float64")
    specificities = {ct: pd.DataFrame(index=ref_celltypes, columns=tree_names, dtype="float64") for ct in celltypes}
    for i in ixs:
        for ct in celltypes:
            if (masks is None) or (np.sum(masks[ct]) > 0):
                X = X_test if (masks is None) else X_test[masks[ct], :]
                y = y_test[ct] if (masks is None) else y_test[ct][masks[ct]]
                prediction = ct_trees[ct][i].predict(X)
                report = classification_report(y, prediction, output_dict=True)
                summary_metric.loc[ct, str(i)] = report["macro avg"]["f1-score"]
                for ct2 in [c for c in ref_celltypes if not (c == ct)]:
                    idxs = (cts_test == ct2) if (masks is None) else (cts_test[masks[ct]] == ct2)
                    if np.sum(idxs) > 0:
                        specificity = np.sum(prediction[idxs] == y[idxs]) / np.sum(idxs)
                        specificities[ct].loc[ct2, str(i)] = specificity

        if queue is not None:
            queue.put(Signal.UPDATE)

    if queue is not None:
        queue.put(Signal.FINISH)

    return summary_metric, specificities


def pool_eval_ct_tree_helper(f1_and_specificities: Iterable) -> Tuple[pd.DataFrame, Any]:
    """
    TODO: Write docstring

    Notes:
        We parallelize over n_trees.

    Args:
        f1_and_specificities:
    """
    summary_metric_dfs = [val[0] for val in f1_and_specificities]
    specificity_df_dicts = [val[1] for val in f1_and_specificities]
    summary_metric = pd.concat(summary_metric_dfs, axis=1)
    cts = list(specificity_df_dicts[0])
    specificities = {
        ct: pd.concat([specificity_df_dicts[i][ct] for i in range(len(specificity_df_dicts))], axis=1) for ct in cts
    }
    return summary_metric, specificities


def marker_scores(
    adata: sc.AnnData,
    obs_key: str = "celltype",
    groups: Union[Literal["all"], Iterable[str]] = "all",
    reference: str = "rest",
    rankby_abs: bool = False,
) -> pd.DataFrame:
    """Compute marker scores for genes in adata.

    Args:
        adata:
            Data with log normalised counts in adata.X.
        obs_key:
            Column name of adata.obs for which marker scores are calculated.
        groups:
            See sc.tl.rank_genes_groups().
        reference:
            See sc.tl.rank_genes_groups().
        rankby_abs:
            See sc.tl.rank_genes_groups().

    Returns:
        pd.DataFrame:
            Index are genes as in adata.var.index, columns are names of groups in adata.obs[obs_key].
    """
    df = pd.DataFrame(index=adata.var.index)
    adata_ = adata if isinstance(reference, str) else adata[adata.obs[obs_key].isin(reference)]
    ref = reference if isinstance(reference, str) else "rest"
    a = sc.tl.rank_genes_groups(
        adata_,
        obs_key,
        use_raw=False,
        groups=groups,
        reference=ref,
        n_genes=adata.n_vars,
        rankby_abs=rankby_abs,
        copy=True,
        method="wilcoxon",
        corr_method="benjamini-hochberg",
    )
    names = a.uns["rank_genes_groups"]["scores"].dtype.names
    marker_scores = {
        name: pd.DataFrame(
            index=a.uns["rank_genes_groups"]["names"][name], data={name: a.uns["rank_genes_groups"]["scores"][name]}
        )
        for name in names
    }
    for name in names:
        df = df.join(marker_scores[name])
    return df
