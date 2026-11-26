"""The fast paths (on by default, SPAPROS_FAST=0 turns them off) must give bitwise the same results as the original code.

Each test runs the original code and the fast code on the same input and compares every output byte for byte. It also
checks that the fast code was actually used, so a test can not pass by comparing the original code with itself.
"""

import numpy as np
import pandas as pd
import pytest

from spapros import se
from spapros.evaluation import _fast_forest
from spapros.evaluation.evaluation import single_forest_classifications
from spapros.selection import _fast_de
from spapros.selection.selection_methods import marker_scores


@pytest.fixture()
def fast_paths(monkeypatch):
    """Switch the fast paths on or off, and count how often they run."""
    calls = {"forest": 0, "de": 0}
    train_forest, wilcoxon = _fast_forest.train_forest, _fast_de.wilcoxon_rest_scores

    def counted_train_forest(*args, **kwargs):
        calls["forest"] += 1
        return train_forest(*args, **kwargs)

    def counted_wilcoxon(*args, **kwargs):
        calls["de"] += 1
        return wilcoxon(*args, **kwargs)

    monkeypatch.setattr(_fast_forest, "train_forest", counted_train_forest)
    monkeypatch.setattr(_fast_de, "wilcoxon_rest_scores", counted_wilcoxon)

    def set_enabled(enabled):
        monkeypatch.setattr(_fast_forest, "ENABLED", enabled)
        monkeypatch.setattr(_fast_de, "ENABLED", enabled)
        calls["forest"] = calls["de"] = 0
        return calls

    return set_enabled


def tree_bytes(clf):
    if not hasattr(clf, "tree_"):
        return b"unfitted"
    t = clf.tree_
    attrs = ["children_left", "children_right", "feature", "threshold", "impurity", "n_node_samples", "value"]
    return b"".join(np.ascontiguousarray(getattr(t, a)).tobytes() for a in attrs) + clf.feature_importances_.tobytes()


def assert_identical(a, b, path="result"):
    assert type(a) is type(b), f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True, obj=path)
        for col in a.columns:
            x, y = a[col].to_numpy(), b[col].to_numpy()
            if x.dtype.kind == "f":
                assert x.tobytes() == y.tobytes(), f"{path}[{col!r}]: float bytes differ"
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b, check_exact=True, obj=path)
    elif isinstance(a, dict):
        assert list(a) == list(b), f"{path}: keys differ"
        for k in a:
            assert_identical(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: lengths differ"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_identical(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.tobytes() == b.tobytes(), f"{path}: arrays differ"
    elif hasattr(a, "fit") and hasattr(a, "predict"):
        assert tree_bytes(a) == tree_bytes(b), f"{path}: trees differ"
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_select_probeset_identical(adata_pbmc3k, fast_paths, n_jobs):
    results = {}
    for enabled in [False, True]:
        calls = fast_paths(enabled)
        selector = se.ProbesetSelector(
            adata_pbmc3k.copy(),
            celltype_key="celltype",
            n=30,
            seed=0,
            n_jobs=n_jobs,
            verbosity=0,
            save_dir=None,
            forest_hparams={"n_trees": 10, "subsample": 200, "test_subsample": 400},
        )
        selector.select_probeset()
        results[enabled] = {
            "probeset": selector.probeset,
            "selection": selector.selection,
            "forest_results": selector.forest_results,
            "forest_clfs": selector.forest_clfs,
        }
        if enabled:
            assert calls["forest"] > 0 and calls["de"] > 0, "fast paths were not used"
        else:
            assert calls["forest"] == 0 and calls["de"] == 0, "fast paths ran while switched off"
    assert_identical(results[False], results[True])


@pytest.mark.parametrize(
    "groups, reference",
    [
        ("all", "rest"),
        (["B cells", "NK cells", "Megakaryocytes"], "rest"),
        (["B cells", "NK cells"], ["B cells", "NK cells", "CD4 T cells", "Dendritic cells"]),
    ],
)
@pytest.mark.parametrize("obs_dtype", ["category", "object"])
def test_marker_scores_identical(adata_pbmc3k, fast_paths, groups, reference, obs_dtype):
    adata = adata_pbmc3k.copy()
    adata.obs["celltype"] = adata.obs["celltype"].astype(str).astype(obs_dtype)
    results = {}
    for enabled in [False, True]:
        calls = fast_paths(enabled)
        results[enabled] = marker_scores(adata, obs_key="celltype", groups=groups, reference=reference)
        # string columns are left to scanpy: their category order depends on the anndata version
        assert calls["de"] == int(enabled and obs_dtype == "category")
    assert_identical(results[False], results[True])


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_forest_with_reference_celltypes_identical(adata_pbmc3k, fast_paths, n_jobs):
    """Covers the masked training/evaluation used for secondary trees, including a cell type without references."""
    genes = list(adata_pbmc3k.var_names[adata_pbmc3k.var["highly_variable"]][:40])
    ct_spec_ref = {
        "CD4 T cells": ["CD8 T cells", "NK cells"],
        "CD14+ Monocytes": ["FCGR3A+ Monocytes", "Dendritic cells"],
        "B cells": ["Dendritic cells"],
        "NK cells": [],
    }
    results = {}
    for enabled in [False, True]:
        calls = fast_paths(enabled)
        results[enabled] = single_forest_classifications(
            adata_pbmc3k.copy(),
            genes,
            celltypes=list(ct_spec_ref),
            ref_celltypes="all",
            ct_key="celltype",
            ct_spec_ref=ct_spec_ref,
            seed=0,
            n_trees=8,
            subsample=150,
            test_subsample=300,
            return_clfs=True,
            n_jobs=n_jobs,
        )
        assert calls["forest"] == int(enabled)
    assert_identical(results[False], results[True])


def test_macro_f1_closed_form_matches_sklearn():
    assert _fast_forest._f1_closed_form_matches_sklearn()
