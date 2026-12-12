"""Tune scalar CPU hist categorical splits on the PR #12587 dataset suite."""

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import xgboost as xgb
from dxgb_bench.datasets.public import (
    DATASETS,
    DEFAULT_CACHE,
    DatasetArrays,
    PublicDatasetPipeline,
)
from dxgb_bench.datasets.public.registry import CATEGORICAL_SUITE
from dxgb_bench.datasets.public.storage import file_lock, write_json
from joblib import Parallel, cpu_count, delayed, parallel_config
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

METHODS = ("fission", "fisher", "onehot", "random", "noisy_order", "fission_tuned")
GRID = tuple(product((4, 6), (1, 10), (1, 10)))  # depth, minimum child weight, L2
SCALES = (1.0, 0.25, 0.5, 2.0)

Rows = npt.NDArray[np.intp]
Params = dict[str, str | int | float]


class SuiteArgs(argparse.Namespace):
    datasets: Sequence[str]
    list: bool
    cache_dir: Path
    offline: bool
    output: Path
    folds: int
    seed: int
    threads: int
    patience: int
    min_improvement: float
    library_sha256: str


class CVResult(TypedDict):
    cv_loss: float
    rounds: int
    trained_rounds: int


class Trial(CVResult):
    method: str
    # In memory the grid uses tuples. JSON reloads them as lists.
    tree: Sequence[int]
    scale: float


class TestResult(Trial):
    params: Params
    raw_test_loss: float
    test_loss: float
    training_target_scale: float
    metric: str


class Checkpoint(TypedDict):
    dataset: str
    task: str
    config: dict[str, str | int | float]
    trials: list[Trial]
    results: dict[str, TestResult]
    fold_sigmas: NotRequired[list[float]]
    refit_sigma: NotRequired[float]
    n_train: NotRequired[int]
    n_test: NotRequired[int]
    split_kind: NotRequired[str]


def split_params(method: str) -> Params:
    # CPU hist uses signed 32-bit bin counts and a strict < test for one-hot.
    onehot = method == "onehot"
    return dict(
        cat_partition_method="fisher" if onehot else method,
        max_cat_to_onehot=int(np.iinfo(np.uint32).max) if onehot else 1,
        max_cat_threshold=int(np.iinfo(np.int32).max),
    )


def holdout(data: DatasetArrays, seed: int) -> tuple[Rows, Rows]:
    rows = np.arange(len(data.y), dtype=np.intp)
    if data.spec.split_kind == "official_test":
        assert data.split is not None
        return rows[data.split != 2], rows[data.split == 2]
    if data.spec.split_kind == "blocked":
        train, test = np.split(rows, [len(rows) * 4 // 5])
        return train, test
    strata = data.y if data.spec.task == "classification" else None
    train, test = train_test_split(
        rows, test_size=0.2, stratify=strata, random_state=seed
    )
    return train, test


def folds(
    data: DatasetArrays, rows: Rows, n_folds: int, seed: int
) -> list[tuple[Rows, Rows]]:
    if data.spec.split_kind == "blocked":
        splits = TimeSeriesSplit(n_folds).split(rows)
    elif data.spec.task == "classification":
        splits = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(
            rows, data.y[rows]
        )
    else:
        splits = KFold(n_folds, shuffle=True, random_state=seed).split(rows)
    return [(rows[train], rows[valid]) for train, valid in splits]


def matrix(
    data: DatasetArrays,
    rows: Rows,
    threads: int,
    ref: xgb.QuantileDMatrix | None = None,
) -> xgb.QuantileDMatrix:
    frame = data.X.iloc[rows] if isinstance(data.X, pd.DataFrame) else data.X[rows]
    return xgb.QuantileDMatrix(
        frame,
        label=data.y[rows].ravel(),
        enable_categorical=True,
        nthread=threads,
        ref=ref,
    )


@dataclass
class Fold:
    train: xgb.QuantileDMatrix
    valid: xgb.QuantileDMatrix
    sigma: float = 1.0


def make_fold(data: DatasetArrays, train: Rows, valid: Rows, threads: int) -> Fold:
    dt = matrix(data, train, threads)
    return Fold(dt, matrix(data, valid, threads, ref=dt))


def native_loss(model: xgb.Booster, dmat: xgb.DMatrix, iteration: int) -> float:
    value = float(model.eval_set([(dmat, "eval")], iteration).rsplit(":", 1)[1])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite evaluation loss at round {iteration + 1}")
    return value


def tune_rounds(
    parts: Sequence[Fold],
    params: Params,
    scale: float,
    patience: int,
    min_improvement: float,
) -> CVResult:
    """Boost all folds in lockstep until pooled validation loss stops improving."""
    models = [
        xgb.Booster(
            dict(params, cat_fission_sigma=part.sigma * scale),
            cache=[part.train, part.valid],
        )
        for part in parts
    ]
    weights = np.array([part.valid.num_row() for part in parts], dtype=float)
    weights /= weights.sum()
    regression = params["eval_metric"] == "rmse"
    best = reference = math.inf
    rounds = best_round = last_progress = 0
    while True:
        losses = []
        for model, part in zip(models, parts, strict=True):
            model.update(part.train, rounds)
            losses.append(native_loss(model, part.valid, rounds))
        loss = (
            math.sqrt(weights @ np.square(losses))
            if regression
            else float(weights @ losses)
        )
        rounds += 1
        if loss < best:
            best, best_round = loss, rounds
        if loss < reference * (1.0 - min_improvement):
            reference, last_progress = loss, rounds
        if rounds - last_progress >= patience:
            return dict(cv_loss=best, rounds=best_round, trained_rounds=rounds)


def estimate_sigma(
    data: DatasetArrays, rows: Rows, base: Params, args: SuiteArgs
) -> float:
    """Training-only estimate. Classification scales assume calibrated probabilities."""
    if data.spec.task == "classification":
        # Binary logistic has H=p(1-p). For softprob E[H] is 2p(1-p) under calibration.
        return 1.0 if data.spec.classes == 2 else math.sqrt(0.5)
    parts = [
        make_fold(data, tr, va, args.threads)
        for tr, va in folds(data, rows, args.folds, args.seed)
    ]
    pilot = dict(base, **split_params("fisher"), max_depth=3)
    return tune_rounds(parts, pilot, 1.0, args.patience, args.min_improvement)[
        "cv_loss"
    ]


def run_dataset(data: DatasetArrays, args: SuiteArgs) -> dict[str, TestResult]:
    name = data.spec.name
    path = args.output / f"{name}.json"
    config: dict[str, str | int | float] = dict(
        seed=args.seed,
        folds=args.folds,
        patience=args.patience,
        min_improvement=args.min_improvement,
        threads=args.threads,
        xgboost=xgb.__version__,
        library_sha256=args.library_sha256,
        source_sha256=data.metadata["source_sha256"],
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    state: Checkpoint = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            dataset=name, task=data.spec.task, config=config, trials=[], results={}
        )
    )
    if state["config"] != config:
        raise ValueError(
            f"{path} belongs to another configuration. Choose a separate --output."
        )
    if set(state["results"]) == set(METHODS):
        return state["results"]

    learn, test = holdout(data, args.seed)
    base: Params = dict(
        tree_method="hist",
        device="cpu",
        nthread=args.threads,
        seed=args.seed,
        learning_rate=0.05,
    )
    if data.spec.task == "regression":
        metric = "rmse"
        base.update(objective="reg:squarederror")
    elif data.spec.classes == 2:
        metric = "logloss"
        base.update(objective="binary:logistic")
    else:
        metric = "mlogloss"
        base.update(objective="multi:softprob", num_class=data.spec.classes)
    base["eval_metric"] = metric
    split = folds(data, learn, args.folds, args.seed)
    parts = [make_fold(data, tr, va, args.threads) for tr, va in split]
    if "fold_sigmas" not in state:
        state["fold_sigmas"] = [estimate_sigma(data, tr, base, args) for tr, _ in split]
        state["refit_sigma"] = estimate_sigma(data, learn, base, args)
        state["n_train"] = len(learn)
        state["n_test"] = len(test)
        state["split_kind"] = data.spec.split_kind
        write_json(path, state)
    for part, sigma in zip(parts, state["fold_sigmas"], strict=True):
        part.sigma = sigma

    done = {(t["method"], tuple(t["tree"]), t["scale"]) for t in state["trials"]}
    for method in METHODS:
        trial_method = "fission" if method == "fission_tuned" else method
        scales = SCALES if method == "fission_tuned" else (1.0,)
        for tree, scale in product(GRID, scales):
            key = (trial_method, tree, scale)
            if key in done:
                continue
            p = dict(
                base,
                **split_params(trial_method),
                max_depth=tree[0],
                min_child_weight=tree[1],
                reg_lambda=tree[2],
            )
            trial = tune_rounds(parts, p, scale, args.patience, args.min_improvement)
            state["trials"].append(
                dict(method=trial_method, tree=tree, scale=scale, **trial)
            )
            write_json(path, state)
            done.add(key)
            print(
                f"{name} {trial_method} {tree} scale={scale:g} CV={trial['cv_loss']:.6g} "
                f"rounds={trial['rounds']}",
                flush=True,
            )

    # Only now use the external test set. Release fold histograms before refitting.
    del parts, part
    train = matrix(data, learn, args.threads)
    heldout = matrix(data, test, args.threads, ref=train)
    norm = (
        float(np.std(data.y[learn], dtype=np.float64))
        if data.spec.task == "regression"
        else 1.0
    )
    for method in METHODS:
        if method in state["results"]:
            continue
        trial_method = "fission" if method == "fission_tuned" else method
        candidates = [
            t
            for t in state["trials"]
            if t["method"] == trial_method
            and (method == "fission_tuned" or t["scale"] == 1.0)
        ]
        best = min(candidates, key=lambda t: (t["cv_loss"], t["rounds"]))
        depth, child, reg = best["tree"]
        p = dict(
            base,
            **split_params(trial_method),
            cat_fission_sigma=best["scale"] * state["refit_sigma"],
            max_depth=depth,
            min_child_weight=child,
            reg_lambda=reg,
        )
        model = xgb.train(p, train, num_boost_round=best["rounds"])
        loss = native_loss(model, heldout, best["rounds"] - 1)
        state["results"][method] = dict(
            **best,
            params=p,
            raw_test_loss=loss,
            test_loss=loss / norm,
            training_target_scale=norm,
            metric=metric,
        )
        write_json(path, state)
    return state["results"]


def benchmark_dataset(name: str, args: SuiteArgs) -> tuple[str, dict[str, float]]:
    # Arrow has its own pool for reading the prepared dataset.
    pa.set_cpu_count(args.threads)
    pipeline = PublicDatasetPipeline(args.cache_dir)
    with file_lock(args.output / f"{name}.lock"):
        result = run_dataset(pipeline.ensure(name, offline=args.offline), args)
    return name, {method: result[method]["test_loss"] for method in METHODS}


def check_build() -> None:
    d = xgb.DMatrix(
        np.arange(4).reshape(-1, 1), label=[0, 1, 0, 1], feature_types=["c"]
    )
    model = xgb.train(
        dict(
            tree_method="hist",
            device="cpu",
            max_cat_to_onehot=1,
            cat_partition_method="fission",
            nthread=1,
        ),
        d,
        1,
    )
    updater = json.loads(model.save_config())["learner"]["gradient_booster"]["updater"]
    if not any(
        u.get("cpu_cat_param", {}).get("cat_partition_method") == "fission"
        for u in updater
    ):
        raise RuntimeError(
            "Load the CPU hist XGBoost build with cat_partition_method=fission."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=CATEGORICAL_SUITE, default=CATEGORICAL_SUITE
    )
    parser.add_argument(
        "--list", action="store_true", help="List the categorical suite and exit."
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("cat-fission-tuned-results")
    )
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threads", type=int, default=4, help="CPU threads per dataset (default: 4)."
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Rounds without meaningful CV improvement.",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.0,
        help="Fractional decrease in pooled CV loss that resets patience.",
    )
    args = parser.parse_args(namespace=SuiteArgs())
    if args.list:
        for name in args.datasets:
            print(name, DATASETS[name].task)
        return
    if (
        args.folds < 2
        or min(args.threads, args.patience) < 1
        or not 0 <= args.min_improvement < 1
    ):
        parser.error(
            "Use folds >= 2, positive patience and threads, and 0 <= min-improvement < 1."
        )
    check_build()
    with Path(xgb.build_info()["libxgboost"]).open("rb") as lib:
        args.library_sha256 = hashlib.file_digest(lib, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = list(dict.fromkeys(args.datasets))
    available = cpu_count()  # Honors process affinity and CPU quotas.
    workers = min(len(datasets), max(1, available // args.threads))
    print(
        f"{available} available CPUs; running up to {workers} datasets concurrently "
        f"with {args.threads} threads each.",
        flush=True,
    )
    with parallel_config(backend="loky", inner_max_num_threads=args.threads):
        scores = dict(
            Parallel(n_jobs=workers, batch_size=1)(
                delayed(benchmark_dataset)(name, args) for name in datasets
            )
        )
    table = pd.DataFrame.from_dict(scores, orient="index")
    print(table.to_string())
    print("\nGeometric mean of test loss ratios to Fisher")
    print(np.exp(np.log(table.div(table["fisher"], axis=0)).mean()).to_string())


if __name__ == "__main__":
    main()
