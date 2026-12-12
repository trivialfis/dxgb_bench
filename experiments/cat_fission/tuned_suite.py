"""Tune scalar CPU hist categorical splits on the PR #12587 dataset suite."""

import argparse
import hashlib
import json
import math
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from dxgb_bench.datasets.public import (
    DATASETS,
    DEFAULT_CACHE,
    DatasetArrays,
    PublicDatasetPipeline,
)
from dxgb_bench.datasets.public.registry import CATEGORICAL_SUITE
from dxgb_bench.datasets.public.storage import file_lock, write_json

METHODS = ("fission", "fisher", "onehot", "random", "noisy_order")
TREE_GRID = {"max_depth": (4, 6), "min_child_weight": (1, 10), "reg_lambda": (1, 10)}
TREES = tuple(product(*TREE_GRID.values()))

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
    jobs: int
    patience: int
    max_rounds: int
    trials: int
    min_improvement: float
    library_sha256: str


class CVResult(TypedDict):
    cv_loss: float
    rounds: int
    trained_rounds: int


class Trial(CVResult):
    method: str
    tree: Sequence[int]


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


def make_fold(
    data: DatasetArrays, train: Rows, valid: Rows, threads: int, sigma: float = 1.0
) -> Fold:
    dt = matrix(data, train, threads)
    return Fold(dt, matrix(data, valid, threads, ref=dt), sigma)


def native_loss(model: xgb.Booster, dmat: xgb.DMatrix, iteration: int) -> float:
    value = float(model.eval_set([(dmat, "eval")], iteration).rsplit(":", 1)[1])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite evaluation loss at round {iteration + 1}")
    return value


def tune_rounds(
    parts: Sequence[Fold],
    params: Params,
    args: SuiteArgs,
) -> CVResult:
    """Boost all folds in lockstep until pooled validation loss stops improving."""
    models = [
        xgb.Booster(
            dict(params, cat_fission_sigma=part.sigma),
            cache=[part.train, part.valid],
        )
        for part in parts
    ]
    weights = np.array([part.valid.num_row() for part in parts], dtype=float)
    weights /= weights.sum()
    regression = params["eval_metric"] == "rmse"
    best = reference = math.inf
    rounds = best_round = last_progress = 0
    while rounds < args.max_rounds:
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
        if loss < reference * (1.0 - args.min_improvement):
            reference, last_progress = loss, rounds
        if rounds - last_progress >= args.patience:
            break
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
    return tune_rounds(parts, pilot, args)["cv_loss"]


def tune_method(
    method: str,
    study: optuna.Study,
    evaluate: Callable[[str, tuple[int, int, int]], CVResult],
    args: SuiteArgs,
) -> list[Trial]:
    # Pair the initial tree settings across methods, even for a partial grid.
    trees = [TREES[i] for i in np.random.default_rng(args.seed).permutation(len(TREES))]
    budget = min(args.trials, len(trees))
    queued_or_completed: set[int] = set()
    completed = 0
    for t in study.get_trials(deepcopy=False):
        if t.state == optuna.trial.TrialState.RUNNING:
            # We hold the dataset lock, so this trial belonged to an interrupted run.
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
        if t.state == optuna.trial.TrialState.COMPLETE:
            completed += 1
        if t.state in (
            optuna.trial.TrialState.COMPLETE,
            optuna.trial.TrialState.WAITING,
        ):
            if "grid_index" in t.user_attrs:
                queued_or_completed.add(t.user_attrs["grid_index"])
    for i, tree in enumerate(trees[:budget]):
        if i not in queued_or_completed:
            initial: Params = dict(zip(TREE_GRID, tree, strict=True))
            study.enqueue_trial(initial, user_attrs={"grid_index": i})

    def objective(trial: optuna.Trial) -> float:
        tree = (
            trial.suggest_categorical("max_depth", TREE_GRID["max_depth"]),
            trial.suggest_categorical(
                "min_child_weight", TREE_GRID["min_child_weight"]
            ),
            trial.suggest_categorical("reg_lambda", TREE_GRID["reg_lambda"]),
        )
        result = evaluate(method, tree)
        trial.set_user_attr("rounds", result["rounds"])
        trial.set_user_attr("trained_rounds", result["trained_rounds"])
        return result["cv_loss"]

    remaining = budget - completed
    if remaining:
        study.optimize(objective, n_trials=remaining, n_jobs=min(args.jobs, remaining))

    records: list[Trial] = []
    for t in study.get_trials(
        states=(optuna.trial.TrialState.COMPLETE,), deepcopy=False
    ):
        assert t.value is not None
        records.append(
            dict(
                method=method,
                tree=[t.params[k] for k in TREE_GRID],
                cv_loss=t.value,
                rounds=t.user_attrs["rounds"],
                trained_rounds=t.user_attrs["trained_rounds"],
            )
        )
    return records


def run_dataset(data: DatasetArrays, args: SuiteArgs) -> dict[str, TestResult]:
    name = data.spec.name
    path = args.output / f"{name}.json"
    config: dict[str, str | int | float] = dict(
        seed=args.seed,
        folds=args.folds,
        patience=args.patience,
        max_rounds=args.max_rounds,
        trials=args.trials,
        optuna=optuna.__version__,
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
    if "fold_sigmas" not in state:
        state["fold_sigmas"] = [estimate_sigma(data, tr, base, args) for tr, _ in split]
        state["refit_sigma"] = estimate_sigma(data, learn, base, args)
        state["n_train"] = len(learn)
        state["n_test"] = len(test)
        state["split_kind"] = data.spec.split_kind
        write_json(path, state)

    def evaluate(method: str, tree: tuple[int, int, int]) -> CVResult:
        # Each simultaneous fit owns its matrices and boosters.
        parts = [
            make_fold(data, tr, va, args.threads, sigma)
            for (tr, va), sigma in zip(split, state["fold_sigmas"], strict=True)
        ]
        params = dict(
            base, **split_params(method), **dict(zip(TREE_GRID, tree, strict=True))
        )
        return tune_rounds(parts, params, args)

    journal = path.with_suffix(".journal")
    # A killed Optuna writer can leave its symlink behind. The dataset lock
    # guarantees that no writer is active when we reopen the journal.
    writer_lock = journal.with_suffix(".journal.lock")
    if writer_lock.is_symlink() and writer_lock.readlink() == journal.resolve():
        writer_lock.unlink()
    storage = optuna.storages.JournalStorage(
        optuna.storages.JournalFileStorage(str(journal.resolve()))
    )
    study_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    winners: dict[str, Trial] = {}
    for method in METHODS:
        study = optuna.create_study(
            study_name=f"{name}-{method}-{study_id}",
            direction="minimize",
            storage=storage,
            load_if_exists=True,
        )
        records = tune_method(method, study, evaluate, args)
        winners[method] = min(records, key=lambda t: (t["cv_loss"], t["rounds"]))
        state["trials"] = [
            t for t in state["trials"] if t["method"] != method
        ] + records
        write_json(path, state)

    # Only now use the external test set.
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
        best = winners[method]
        p = dict(
            base,
            **split_params(method),
            cat_fission_sigma=state["refit_sigma"],
            **dict(zip(TREE_GRID, best["tree"], strict=True)),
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


def report_results(scores: dict[str, dict[str, float]], output: Path) -> None:
    table = pd.DataFrame.from_dict(scores, orient="index")
    print("\nHeld-out loss (lower is better)")
    print(table.to_string())
    table.rename_axis("dataset").to_csv(output / "heldout-loss.csv")
    comparisons = []
    for baseline in ("fisher", "onehot"):
        for method in METHODS:
            reference, loss = table[baseline], table[method]
            positive = (reference > 0) & (loss > 0)
            ratios = loss[positive] / reference[positive]
            comparisons.append(
                dict(
                    baseline=baseline,
                    method=method,
                    geometric_mean_loss_ratio=np.exp(np.log(ratios).mean()),
                    ratio_datasets=len(ratios),
                    wins=int((loss < reference).sum()),
                    ties=int((loss == reference).sum()),
                    losses=int((loss > reference).sum()),
                )
            )
    comparison = pd.DataFrame(comparisons)
    print("\nPaired held-out comparisons (ratio below 1 favors the method)")
    print(comparison.to_string(index=False))
    comparison.to_csv(output / "comparison.csv", index=False)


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
        "--threads", type=int, default=4, help="XGBoost threads per fit (default: 4)."
    )
    parser.add_argument(
        "--jobs",
        type=int,
        help="Maximum concurrent Optuna trials (default: available CPUs divided by --threads).",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=3000,
        help="Maximum boosting rounds per CV fit (default: %(default)s).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=len(TREES),
        help="Maximum tree configurations per method and dataset (default: %(default)s, the full grid).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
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
        or (args.jobs is not None and args.jobs < 1)
        or min(args.threads, args.patience, args.max_rounds, args.trials) < 1
        or not 0 <= args.min_improvement < 1
    ):
        parser.error(
            "Use folds >= 2, positive jobs, patience, threads, max-rounds and trials, and 0 <= min-improvement < 1."
        )
    check_build()
    with Path(xgb.build_info()["libxgboost"]).open("rb") as lib:
        args.library_sha256 = hashlib.file_digest(lib, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = list(dict.fromkeys(args.datasets))
    if args.jobs is None:
        available = int(subprocess.check_output(["nproc"], text=True))
        args.jobs = max(1, available // args.threads)
    print(
        f"{args.jobs} concurrent Optuna trials, {args.threads} XGBoost threads per fit.",
        flush=True,
    )
    pipeline = PublicDatasetPipeline(args.cache_dir)
    scores = {}
    for name in datasets:
        with file_lock(args.output / f"{name}.lock"):
            result = run_dataset(pipeline.ensure(name, offline=args.offline), args)
        scores[name] = {method: result[method]["test_loss"] for method in METHODS}
        print(name, scores[name], flush=True)

    report_results(scores, args.output)


if __name__ == "__main__":
    main()
