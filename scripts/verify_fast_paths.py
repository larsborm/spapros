"""Run ProbesetSelector.select_probeset with the original code (SPAPROS_FAST=0) and with the fast paths
(SPAPROS_FAST=1) on your data, then check that every output is bitwise identical and print per-stage timings.

    python scripts/verify_fast_paths.py data.h5ad --ct-key celltype [--genes-key highly_variable] [--n 50]
        [--n-jobs -1] [--n-trees 50] [--out verify_out]

Use a smaller --n-trees (e.g. 10) for a quicker check; identity does not depend on it.
"""

import argparse
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def tree_bytes(t):
    if not hasattr(t, "tree_"):
        return b"unfitted"
    tr = t.tree_
    attrs = [
        "children_left",
        "children_right",
        "feature",
        "threshold",
        "impurity",
        "n_node_samples",
        "weighted_n_node_samples",
        "value",
    ]
    return (
        b"".join(np.ascontiguousarray(getattr(tr, a)).tobytes() for a in attrs)
        + t.feature_importances_.tobytes()
        + np.asarray(t.classes_).astype(str).tobytes()
    )


def to_comparable(obj):
    """Replace sklearn trees by their raw bytes so results can be pickled and compared."""
    if isinstance(obj, dict):
        return {k: to_comparable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_comparable(v) for v in obj)
    if hasattr(obj, "fit") and hasattr(obj, "predict"):
        return ("tree", tree_bytes(obj))
    return obj


def diff(a, b, path="", out=None):
    out = [] if out is None else out
    if type(a) is not type(b):
        out.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
    elif isinstance(a, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            for c in a.columns:
                x, y = a[c].to_numpy(), b[c].to_numpy()
                if x.dtype.kind == "f" and x.tobytes() != y.tobytes():
                    out.append(f"{path}[{c!r}]: float bytes differ")
        except AssertionError as e:
            out.append(f"{path}: {str(e)[:300]}")
    elif isinstance(a, pd.Series):
        try:
            pd.testing.assert_series_equal(a, b, check_exact=True)
        except AssertionError as e:
            out.append(f"{path}: {str(e)[:300]}")
    elif isinstance(a, dict):
        if list(a) != list(b):
            out.append(f"{path}: keys {list(a)} vs {list(b)}")
        for k in a:
            if k in b:
                diff(a[k], b[k], f"{path}[{k!r}]", out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, np.ndarray):
        if a.shape != b.shape or a.tobytes() != b.tobytes():
            out.append(f"{path}: arrays differ")
    else:
        try:
            if a != b:
                out.append(f"{path}: {a!r} vs {b!r}")
        except Exception:
            if pickle.dumps(a) != pickle.dumps(b):
                out.append(f"{path}: objects differ")
    return out


def worker(args):
    import scanpy as sc

    import spapros as sp

    adata = sc.read_h5ad(args.h5ad)
    save_dir = tempfile.mkdtemp(prefix=f"spapros_fast{os.environ['SPAPROS_FAST']}_")
    selector = sp.se.ProbesetSelector(
        adata,
        args.ct_key,
        genes_key=args.genes_key or None,
        n=args.n,
        n_jobs=args.n_jobs,
        verbosity=0,
        save_dir=save_dir,
        forest_hparams={"n_trees": args.n_trees, "subsample": 1000, "test_subsample": 3000},
    )
    selector.select_probeset()
    res = {
        "probeset": selector.probeset,
        "selection": selector.selection,
        "forest_results": selector.forest_results,
        "forest_clfs": selector.forest_clfs,
        "times": pd.read_csv(os.path.join(save_dir, "time_measurements.csv"), index_col=0),
    }
    with open(args.dump, "wb") as f:
        pickle.dump(to_comparable(res), f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("h5ad")
    p.add_argument("--ct-key", required=True)
    p.add_argument("--genes-key", default="highly_variable")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--n-trees", type=int, default=50)
    p.add_argument("--out", default="verify_out")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--dump", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args)

    os.makedirs(args.out, exist_ok=True)
    dumps = {}
    for mode in ["0", "1"]:
        dumps[mode] = os.path.join(args.out, f"result_fast{mode}.pkl")
        cmd = [
            sys.executable,
            __file__,
            args.h5ad,
            "--ct-key",
            args.ct_key,
            "--genes-key",
            args.genes_key,
            "--n",
            str(args.n),
            "--n-jobs",
            str(args.n_jobs),
            "--n-trees",
            str(args.n_trees),
            "--worker",
            "--dump",
            dumps[mode],
        ]
        print(f"running SPAPROS_FAST={mode} ...", flush=True)
        subprocess.run(cmd, check=True, env={**os.environ, "SPAPROS_FAST": mode})

    ref, new = (pickle.load(open(dumps[m], "rb")) for m in ["0", "1"])
    t_ref, t_new = ref.pop("times"), new.pop("times")
    print("\nper-stage wall time (s):")
    tt = pd.concat(
        [t_ref.set_index("step")["time (s)"].rename("original"), t_new.set_index("step")["time (s)"].rename("fast")],
        axis=1,
    )
    tt["speedup"] = tt["original"] / tt["fast"]
    print(tt.round(2).to_string())
    d = diff(ref, new)
    print("\nRESULT:", "all outputs bitwise IDENTICAL" if not d else f"{len(d)} differences")
    for line in d[:30]:
        print("  ", line)
    sys.exit(1 if d else 0)


if __name__ == "__main__":
    main()
