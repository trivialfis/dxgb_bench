"""Compare tuned XGBoost, original CRDA and proposed CRDA on public regression data.

From dxgb_bench, run: python experiments/crda/tuned_suite.py --offline
Install the sibling xgboost checkout's crda/requirements.txt in the benchmark
environment. Override its location with CRDA_XGBOOST_ROOT if necessary.

Each output is a scalar regression problem. Select tree settings and rounds by
pooled inner-fold RMSE. Reuse the tuned baseline as a fold-local teacher. Tune
each student's tree settings and augmentation on the same real validation
folds. Report raw augmentation, including baseline fallback for empty screens.
No significance gate is applied. The external test is used only for scoring.

The baseline exhausts the tree grid. Each variant alternates a full tree-grid
sweep with coordinate sweeps of the paper's augmentation ranges until no
candidate improves CV RMSE. This is a local search. --exhaustive evaluates
the full joint grid. Boosting stops by validation patience. Every completed
candidate is checkpointed. Reusing --output resumes an identical experiment.
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from importlib.metadata import version
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from dxgb_bench.datasets.public import DATASETS, DEFAULT_CACHE, PublicDatasetPipeline
from dxgb_bench.datasets.public.storage import file_lock, sha256, write_json

checkout = Path(
    os.environ.get("CRDA_XGBOOST_ROOT", Path(__file__).resolve().parents[3] / "xgboost")
)
if not (checkout / "crda/regression.py").is_file():
    raise ImportError(
        "Set CRDA_XGBOOST_ROOT to the XGBoost checkout containing crda/regression.py"
    )
sys.path.insert(0, str(checkout))
from crda import Augmentation, augment_regression, screen_features  # noqa: E402

SUITE = tuple(name for name, spec in DATASETS.items() if spec.task == "regression")
METHODS = ("baseline", "original", "proposed")
AUG_GRID = {
    "ratio": (0.5, 0.75, 1.0, 1.25, 1.5),
    "max_features": (1, 2, 3, 4, 5),
    "amplitude": tuple(i / 10 for i in range(1, 11)),
    "synthetic_weight": (0.25, 0.5, 0.75, 1.0),
}


def group_units(data, rows):
    # The registry makes each layout group unique within its location stratum.
    groups, first = np.unique(data.groups[rows], return_index=True)
    return groups, data.strata[rows[first]]


def partitions(data, seed, n_folds):
    rows = np.arange(len(data.y))
    kind = data.spec.split_kind
    gap = int(data.metadata["forecast_horizon_rows"]) if kind == "purged_blocked" else 0
    if kind == "stratified_group":
        groups, strata = group_units(data, rows)
        train_groups, test_groups = train_test_split(
            groups, test_size=0.2, stratify=strata, random_state=seed
        )
        train = rows[np.isin(data.groups, train_groups)]
        test = rows[np.isin(data.groups, test_groups)]
    elif kind in ("blocked", "purged_blocked"):
        boundary = len(rows) * 4 // 5
        train, test = rows[: boundary - gap], rows[boundary:]
    elif kind == "official_test":
        train, test = rows[data.split != 2], rows[data.split == 2]
    elif kind == "random":
        train, test = train_test_split(rows, test_size=0.2, random_state=seed)
    else:
        raise ValueError(f"Unhandled regression split kind {kind}")

    if kind == "stratified_group":
        groups, strata = group_units(data, train)
        splits = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(
            groups, strata
        )
        inner = [
            (
                train[np.isin(data.groups[train], groups[a])],
                train[np.isin(data.groups[train], groups[b])],
            )
            for a, b in splits
        ]
    else:
        splitter = (
            TimeSeriesSplit(n_folds, gap=gap)
            if kind in ("blocked", "purged_blocked")
            else KFold(n_folds, shuffle=True, random_state=seed)
        )
        inner = [(train[a], train[b]) for a, b in splitter.split(train)]
    return train, test, inner


def training_frame(frame, rows):
    X = frame.iloc[rows].reset_index(drop=True)
    for name in X.select_dtypes(include="category"):
        X[name] = X[name].cat.remove_unused_categories()
    return X


def evaluation_frame(frame, rows, train):
    X = frame.iloc[rows].reset_index(drop=True)
    for name in train.select_dtypes(include="category"):
        X[name] = X[name].cat.set_categories(train[name].cat.categories)
    return X


@dataclass
class Fold:
    train: xgb.QuantileDMatrix
    valid: xgb.QuantileDMatrix


def fold(X, y, V, v, threads, weights=None):
    train = xgb.QuantileDMatrix(
        X, label=y, weight=weights, enable_categorical=True, nthread=threads
    )
    return Fold(
        train,
        xgb.QuantileDMatrix(
            V, label=v, enable_categorical=True, ref=train, nthread=threads
        ),
    )


def tree_params(base, tree):
    return dict(
        base,
        **dict(zip(("max_depth", "min_child_weight", "reg_lambda"), tree, strict=True)),
    )


def tune_rounds(parts, params, patience):
    """A numeric fold score denotes an empty-screen fold using its fixed teacher."""
    models = [
        xgb.Booster(params, cache=[part.train, part.valid])
        if isinstance(part, Fold)
        else None
        for part, _ in parts
    ]
    sizes = np.array([size for _, size in parts], dtype=float)
    best = np.inf
    step = best_round = 0
    while True:
        scores = []
        for model, (part, _) in zip(models, parts, strict=True):
            if model is None:
                scores.append(part)
            else:
                model.update(part.train, step)
                scores.append(
                    float(
                        model.eval_set([(part.valid, "valid")], step).rsplit(":", 1)[1]
                    )
                )
        step += 1
        rmse = float(np.sqrt(np.average(np.square(scores), weights=sizes)))
        if not np.isfinite(rmse):
            raise ValueError("Nonfinite validation RMSE")
        if rmse < best:
            best, best_round = rmse, step
        if not any(m is not None for m in models) or step - best_round >= patience:
            return {"cv_rmse": best, "rounds": best_round}


@dataclass
class Teacher:
    X: pd.DataFrame
    y: np.ndarray
    model: xgb.Booster
    p: np.ndarray
    features: dict
    V: pd.DataFrame
    v: np.ndarray
    baseline_rmse: float

    def augmented(self, method, config, seed):
        return augment_regression(
            self.X,
            self.y,
            self.p,
            self.model.inplace_predict,
            self.features[method],
            method,
            config,
            seed,
        )


def train_teacher(X, y, dtrain, params, rounds):
    model = xgb.train(params, dtrain, num_boost_round=rounds)
    p = model.inplace_predict(X)
    return model, p, screen_features(X, y, y - p)


def search_students(evaluate, trees, teacher_tree, exhaustive, max_eligible):
    """Memoization is provided by the checkpoint-backed evaluate function."""
    grid = dict(AUG_GRID)
    grid["max_features"] = tuple(
        n for n in grid["max_features"] if n <= max(1, max_eligible)
    )
    best = evaluate(
        teacher_tree, replace(Augmentation(), max_features=min(2, max(1, max_eligible)))
    )

    def consider(tree, config):
        nonlocal best
        candidate = evaluate(tree, config)
        if candidate["cv_rmse"] < best["cv_rmse"]:
            best = candidate

    if exhaustive:
        for values in product(*grid.values()):
            config = Augmentation(**dict(zip(grid, values, strict=True)))
            for tree in trees:
                consider(tree, config)
    else:
        while True:
            previous = best["cv_rmse"]
            for tree in trees:
                consider(tree, Augmentation(**best["augmentation"]))
            for name, values in grid.items():
                for value in values:
                    consider(
                        best["tree"],
                        replace(Augmentation(**best["augmentation"]), **{name: value}),
                    )
            if best["cv_rmse"] == previous:
                break
    return best


def run_target(frame, y, train, test, inner, base, trees, args, path, signature, seed):
    state = (
        json.loads(path.read_text())
        if path.exists()
        else {"signature": signature, "trials": {}}
    )
    if state["signature"] != signature:
        raise ValueError(
            f"Configuration mismatch at {path}. Choose a separate output directory."
        )
    if "result" in state:
        return state["result"]
    pairs, native = [], []
    for tr, va in inner:
        X = training_frame(frame, tr)
        V = evaluation_frame(frame, va, X)
        pairs.append((X, y[tr], V, y[va]))
        native.append((fold(X, y[tr], V, y[va], args.threads), len(va)))

    def trial(method, tree, config, matrices):
        key = json.dumps([method, list(tree), config], sort_keys=True)
        if key not in state["trials"]:
            result = tune_rounds(matrices(), tree_params(base, tree), args.patience)
            state["trials"][key] = dict(result, tree=list(tree), augmentation=config)
            write_json(path, state)
        return state["trials"][key]

    baseline = min(
        (trial("baseline", tree, None, lambda: native) for tree in trees),
        key=lambda t: (t["cv_rmse"], t["rounds"]),
    )
    teacher_params = tree_params(base, baseline["tree"])
    teachers = []
    for (X, Y, V, v), (part, _) in zip(pairs, native, strict=True):
        model, p, features = train_teacher(
            X, Y, part.train, teacher_params, baseline["rounds"]
        )
        error = float(np.sqrt(np.mean(np.square(v - model.inplace_predict(V)))))
        teachers.append(Teacher(X, Y, model, p, features, V, v, error))
    del native, pairs
    winners = {"baseline": baseline}
    for method in METHODS[1:]:
        # Reuse augmented matrices when sweeping the entire tree grid.
        last_config = last_parts = None

        def evaluate(tree, config):
            def matrices():
                nonlocal last_config, last_parts
                if config != last_config:
                    last_parts = []
                    for teacher in teachers:
                        if teacher.features[method]:
                            X, Y, weights = teacher.augmented(method, config, seed)
                            part = fold(
                                X, Y, teacher.V, teacher.v, args.threads, weights
                            )
                        else:
                            part = teacher.baseline_rmse
                        last_parts.append((part, len(teacher.v)))
                    last_config = config
                return last_parts

            return trial(method, tree, asdict(config), matrices)

        max_eligible = max(len(t.features[method]) for t in teachers)
        if not max_eligible:
            # No fold can distinguish student configurations. Use the tuned
            # teacher's settings if the full training screen later succeeds.
            winners[method] = dict(baseline, augmentation=asdict(Augmentation()))
            continue
        winners[method] = search_students(
            evaluate,
            trees,
            baseline["tree"],
            args.exhaustive,
            max_eligible,
        )

    screening = {
        method: [len(t.features[method]) for t in teachers] for method in METHODS[1:]
    }
    del teachers, last_parts
    # Fix all three winners before touching this target's external test labels.
    X = training_frame(frame, train)
    V = evaluation_frame(frame, test, X)
    Y = y[train]
    dtrain = xgb.QuantileDMatrix(
        X, label=Y, enable_categorical=True, nthread=args.threads
    )
    teacher, p, features = train_teacher(
        X, Y, dtrain, teacher_params, baseline["rounds"]
    )
    results = {}
    for method, best in winners.items():
        model = teacher
        if method != "baseline" and features[method]:
            combined, target, weights = augment_regression(
                X,
                Y,
                p,
                teacher.inplace_predict,
                features[method],
                method,
                Augmentation(**best["augmentation"]),
                seed,
            )
            matrix = xgb.QuantileDMatrix(
                combined,
                label=target,
                weight=weights,
                enable_categorical=True,
                nthread=args.threads,
            )
            model = xgb.train(
                tree_params(base, best["tree"]), matrix, num_boost_round=best["rounds"]
            )
        rmse = float(np.sqrt(np.mean(np.square(y[test] - model.inplace_predict(V)))))
        if not np.isfinite(rmse):
            raise ValueError(f"Nonfinite held-out RMSE for {method}")
        results[method] = dict(
            best,
            rmse=rmse,
            eligible_features=features.get(method),
            fold_eligible_counts=screening.get(method),
        )
    state["result"] = dict(
        methods=results,
        target_scale=float(np.std(Y)),
        n_train=len(train),
        n_test=len(test),
    )
    write_json(path, state)
    return state["result"]


def report(records, output):
    per_target = pd.DataFrame(records)
    per_target.to_csv(output / "heldout-targets.csv", index=False)
    # Equal targets and seeds within a dataset, then one vote per dataset.
    cols = list(METHODS)
    normalized = per_target[cols].div(per_target["training_target_sd"], axis=0)
    table = normalized.groupby(per_target.dataset, sort=False).mean()
    peers = [
        ("original", "baseline"),
        ("proposed", "baseline"),
        ("proposed", "original"),
    ]
    summary = []
    for method, reference in peers:
        a, b = table[method], table[reference]
        positive = (a > 0) & (b > 0)
        ratios = a[positive] / b[positive]
        table[f"{method}_gain_pct_vs_{reference}"] = 100 * (1 - a / b.where(b > 0))
        summary.append(
            {
                "method": method,
                "reference": reference,
                "wins": int((a < b).sum()),
                "ties": int((a == b).sum()),
                "losses": int((a > b).sum()),
                "ratio_datasets": len(ratios),
                "geomean_rmse_ratio": np.exp(np.log(ratios).mean()),
                "median_gain_pct": table[f"{method}_gain_pct_vs_{reference}"].median(),
            }
        )
    table.to_csv(output / "heldout-datasets.csv")
    comparison = pd.DataFrame(summary)
    comparison.to_csv(output / "comparison.csv", index=False)
    print(
        "\nMean target-normalized held-out RMSE (lower is better)\n",
        table.to_string(),
        flush=True,
    )
    print(
        "\nPaired dataset comparisons\n", comparison.to_string(index=False), flush=True
    )


def run_dataset(name, args, trees, base, protocol):
    pipeline = PublicDatasetPipeline(args.cache_dir)
    records = []
    data = pipeline.ensure(name, offline=args.offline)
    frame = (
        data.X
        if isinstance(data.X, pd.DataFrame)
        else pd.DataFrame(data.X, columns=data.feature_names)
    )
    labels = np.asarray(data.y, dtype=float).reshape(len(frame), data.spec.outputs)
    names = (
        data.metadata.get("target_names")
        or data.spec.target_columns
        or [data.spec.target]
    )
    if len(names) != labels.shape[1]:
        raise ValueError(f"{name}: missing target names for {labels.shape[1]} outputs")
    for seed in dict.fromkeys(args.seeds):
        train, test, inner = partitions(data, seed, args.folds)
        directory = args.output / name / str(seed)
        config = dict(
            protocol,
            dataset=name,
            source=data.metadata["source_sha256"],
            split=data.spec.split_kind,
            seed=seed,
        )
        signature = hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest()
        with file_lock(directory / "run.lock"):
            manifest = directory / "protocol.json"
            if manifest.exists() and json.loads(manifest.read_text()) != json.loads(
                json.dumps(config)
            ):
                raise ValueError(f"{manifest} belongs to a different protocol")
            write_json(manifest, config)
            for target, label in enumerate(names):
                print(
                    f"{name} seed={seed} target={target + 1}/{labels.shape[1]}",
                    flush=True,
                )
                result = run_target(
                    frame,
                    labels[:, target],
                    train,
                    test,
                    inner,
                    dict(base, seed=seed),
                    trees,
                    args,
                    directory / f"target-{target}.json",
                    signature,
                    seed,
                )
                sd = result["target_scale"]
                if sd <= 0:
                    raise ValueError(
                        f"Cannot normalize constant training target {name}/{label}"
                    )
                records.append(
                    dict(
                        dataset=name,
                        seed=seed,
                        target=label,
                        training_target_sd=sd,
                        **{m: result["methods"][m]["rmse"] for m in METHODS},
                    )
                )
    return records


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--datasets", nargs="+", choices=SUITE, default=SUITE)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("crda-tuned-results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--jobs", type=int, default=1, help="Number of datasets to run concurrently"
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--patience", type=int, default=10, help="CV rounds without a new best RMSE"
    )
    parser.add_argument(
        "--threads", type=int, default=4, help="XGBoost threads per fit"
    )
    parser.add_argument("--depths", type=int, nargs="+", default=[3, 6, 9])
    parser.add_argument("--child-weights", type=float, nargs="+", default=[1, 10])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[1, 10])
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="Search all combinations of tree and augmentation settings",
    )
    args = parser.parse_args()
    if args.list:
        for name in args.datasets:
            spec = DATASETS[name]
            print(
                f"{name}\t{spec.rows} rows\t{spec.outputs} target(s)\t{spec.split_kind}"
            )
        return
    if (
        args.folds < 2
        or min(args.patience, args.jobs, args.threads, *args.depths) < 1
        or not 0 < args.learning_rate <= 1
    ):
        parser.error(
            "Expected folds >= 2, positive patience, threads, depths, and learning rate in (0, 1]."
        )
    if not all(np.isfinite(x) and x >= 0 for x in args.child_weights + args.lambdas):
        parser.error("Tree weights and penalties must be finite and nonnegative.")

    args.output.mkdir(parents=True, exist_ok=True)
    trees = list(product(args.depths, args.child_weights, args.lambdas))
    base = dict(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        device="cpu",
        max_cat_to_onehot=int(np.iinfo(np.uint32).max),
        learning_rate=args.learning_rate,
        nthread=args.threads,
    )
    protocol = {
        "runner": sha256(Path(__file__)),
        "crda": sha256(checkout / "crda/regression.py"),
        "libxgboost": sha256(Path(xgb.build_info()["libxgboost"])),
        "versions": {
            p: version(p)
            for p in (
                "causal-learn",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "xgboost",
            )
        },
        "folds": args.folds,
        "patience": args.patience,
        "trees": trees,
        "augmentation": AUG_GRID,
        "exhaustive": args.exhaustive,
        "base": base,
    }
    datasets = tuple(dict.fromkeys(args.datasets))
    run = partial(run_dataset, args=args, trees=trees, base=base, protocol=protocol)
    if args.jobs == 1:
        per_dataset = [run(name) for name in datasets]
    else:
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=get_context("spawn")
        ) as pool:
            per_dataset = list(pool.map(run, datasets))
    records = [row for dataset in per_dataset for row in dataset]
    report(records, args.output)


if __name__ == "__main__":
    main()
