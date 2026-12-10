"""The forest and marker score code must give bitwise the same results as the original spapros code.

Each test runs once with the original code (``original_implementation.py``, patched in) and once with the current code,
and compares every output byte for byte. It also checks that the original code really ran in the first run, so the
test can not end up comparing the current code with itself.
"""

import numpy as np
import original_implementation as orig
import pandas as pd
import pytest

from spapros import se
from spapros.evaluation import _forest
from spapros.evaluation.evaluation import get_reference_masks, single_forest_classifications
from spapros.selection import _wilcoxon, selection_methods
from spapros.selection.selection_methods import marker_scores


@pytest.fixture()
def use_original_code(monkeypatch):
    """Call with True to patch the original code in (for the rest of the test), returns counts of its calls."""
    calls = {"forest": 0, "de": 0}

    def train_forest(*args, **kwargs):
        calls["forest"] += 1
        return orig.train_forest(*args, **kwargs)

    def wilcoxon_scores(adata, obs_key, groups="all", reference="rest"):
        calls["de"] += 1
        return orig.marker_scores(adata, obs_key=obs_key, groups=groups, reference=reference)

    def patch(original):
        if original:
            monkeypatch.setattr(_forest, "uniform_samples", orig.uniform_samples)
            monkeypatch.setattr(_forest, "train_forest", train_forest)
            monkeypatch.setattr(_forest, "evaluate_forest", orig.evaluate_forest)
            monkeypatch.setattr(_wilcoxon, "wilcoxon_scores", wilcoxon_scores)
        else:
            monkeypatch.undo()
        return calls

    return patch


def run_both(use_original_code, fn):
    """Results of fn() with the original code and with the current code."""
    calls = use_original_code(True)
    original = fn()
    assert calls["forest"] + calls["de"] > 0, "the original code was not used"
    use_original_code(False)
    return original, fn()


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


@pytest.mark.parametrize("n_jobs, free_memory", [(1, None), (2, None), (4, None), (4, 1)])
def test_select_probeset(adata_pbmc3k, use_original_code, n_jobs, free_memory):
    """free_memory=1 byte: the memory limit lets only one DE test run at a time (in the threaded code path)."""

    def select():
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
        return {
            "probeset": selector.probeset,
            "selection": selector.selection,
            "forest_results": selector.forest_results,
            "forest_clfs": selector.forest_clfs,
        }

    with pytest.MonkeyPatch.context() as mp:  # separate from the fixture's monkeypatch, which run_both undoes
        if free_memory is not None:
            mp.setattr(selection_methods, "_available_memory", lambda: free_memory)
        assert_identical(*run_both(use_original_code, select))


@pytest.mark.parametrize(
    "groups, reference",
    [
        ("all", "rest"),
        (["NK cells", "B cells", "Megakaryocytes"], "rest"),
        (["B cells", "NK cells"], ["B cells", "NK cells", "CD4 T cells", "Dendritic cells"]),
        ("all", "CD14+ Monocytes"),
        (["B cells", "NK cells"], "Dendritic cells"),
    ],
)
@pytest.mark.parametrize("obs_dtype", ["category", "object"])
@pytest.mark.parametrize("chunk_nnz", [None, 1, 4999])
def test_marker_scores(adata_pbmc3k, use_original_code, groups, reference, obs_dtype, chunk_nnz):
    """chunk_nnz: rank the genes in blocks of this many non-zeros (1: one gene per block)."""
    adata = adata_pbmc3k.copy()
    adata.obs["celltype"] = adata.obs["celltype"].astype(str).astype(obs_dtype)
    with pytest.MonkeyPatch.context() as mp:  # separate from the fixture's monkeypatch, which run_both undoes
        if chunk_nnz is not None:
            mp.setattr(_wilcoxon, "CHUNK_NNZ", chunk_nnz)
        assert_identical(
            *run_both(
                use_original_code, lambda: marker_scores(adata, obs_key="celltype", groups=groups, reference=reference)
            )
        )


@pytest.mark.parametrize("obs_dtype", ["category", "object"])
def test_marker_scores_cluster_numbers(adata_pbmc3k, use_original_code, obs_dtype):
    """Leiden-like labels: scanpy orders string columns naturally ("2" before "10")."""
    adata = adata_pbmc3k.copy()
    labels = np.array(["0", "1", "2", "10", "11", "20", "3"])
    adata.obs["leiden"] = labels[np.arange(adata.n_obs) % len(labels)]
    if obs_dtype == "category":
        adata.obs["leiden"] = adata.obs["leiden"].astype("category")
    original, current = run_both(use_original_code, lambda: marker_scores(adata, obs_key="leiden"))
    assert_identical(original, current)
    if obs_dtype == "object":
        assert list(current.columns) == ["0", "1", "2", "3", "10", "11", "20"]


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_forest_with_reference_celltypes(adata_pbmc3k, use_original_code, n_jobs):
    """Covers the masked training/evaluation used for secondary trees, including a cell type without references."""
    genes = list(adata_pbmc3k.var_names[adata_pbmc3k.var["highly_variable"]][:40])
    ct_spec_ref = {
        "CD4 T cells": ["CD8 T cells", "NK cells"],
        "CD14+ Monocytes": ["FCGR3A+ Monocytes", "Dendritic cells"],
        "B cells": ["Dendritic cells"],
        "NK cells": [],
    }

    def forest():
        return single_forest_classifications(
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

    assert_identical(*run_both(use_original_code, forest))


@pytest.mark.parametrize("obs_dtype", ["category", "object"])
def test_uniform_samples(adata_pbmc3k, obs_dtype):
    adata = adata_pbmc3k.copy()
    adata.obs["celltype"] = adata.obs["celltype"].astype(str).astype(obs_dtype)
    adata.obs["train_set"] = np.arange(adata.n_obs) % 3 != 0
    for cts in [["B cells", "Megakaryocytes", "CD4 T cells"], "all"]:
        for subsample in [10, 400]:  # without and with oversampling of small cell types
            original = orig.uniform_samples(adata, "celltype", "train_set", subsample, seed=3, celltypes=cts)
            current = _forest.uniform_samples(adata, "celltype", "train_set", subsample, seed=3, celltypes=cts)
            assert (original[0] != current[0]).nnz == 0 and original[0].dtype == current[0].dtype
            assert_identical(original[1], current[1])
            assert_identical(np.asarray(original[2]), np.asarray(current[2]))


@pytest.mark.parametrize("kind", ["categorical", "series", "object_array", "list", "int_categorical"])
def test_reference_masks_match_isin(kind):
    """get_reference_masks gives {ct: np.isin(cts, ref)} (the original implementation), also with missing values,
    unused categories, references that do not occur and empty references."""
    rng = np.random.default_rng(0)
    names = [f"c{i}" for i in range(12)]
    vals = np.array(names, dtype=object)[rng.integers(0, 10, 5000)]  # c10, c11 never occur
    if kind == "int_categorical":
        names = list(range(12))
        vals = rng.integers(0, 10, 5000)
    cat = pd.Categorical(vals, categories=names)
    if kind != "int_categorical":
        cat[::97] = np.nan  # missing values
    cts = {
        "categorical": cat,
        "int_categorical": cat,
        "series": pd.Series(cat),
        "object_array": np.asarray(cat, dtype=object),
        "list": list(np.asarray(cat, dtype=object)),
    }[kind]
    ct_to_ref = {
        names[0]: [names[0], names[1], names[2]],
        names[3]: [names[3]],
        names[4]: [names[4], names[11], "not a cell type"],
        names[5]: [],
        names[10]: [names[10], names[6]],
    }
    current = get_reference_masks(cts, ct_to_ref)
    assert list(current) == list(ct_to_ref)
    for ct, ref in ct_to_ref.items():
        expected = np.isin(cts, ref)
        assert current[ct].dtype == expected.dtype and current[ct].shape == expected.shape
        assert (current[ct] == expected).all(), ct


def test_celltype_other_is_rejected(adata_pbmc3k):
    adata = adata_pbmc3k.copy()
    adata.obs["celltype"] = adata.obs["celltype"].astype(str).replace("B cells", "other").astype("category")
    with pytest.raises(ValueError, match="'other'"):
        single_forest_classifications(adata, list(adata.var_names[:20]), ct_key="celltype", n_trees=2)


def test_macro_f1_closed_form_matches_sklearn():
    assert _forest._f1_closed_form_matches_sklearn()
