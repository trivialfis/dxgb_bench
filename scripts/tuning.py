"""Compare two XGBoost objectives on the same three folds and 30 configurations.

Run both objectives together

    python scripts/tuning.py together

Or save the baseline and evaluate the variant later

    python scripts/tuning.py baseline --baseline-only
    python scripts/tuning.py variant --baseline-dir baseline

To resume, append --resume to the original command.
RMSE ratios below 1 favor absolute error over the squared error baseline.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import xgboost as xgb
from numpy.typing import NDArray
from sklearn.datasets import make_regression
from sklearn.model_selection import KFold

from dxgb_bench.tuning import (
    ExperimentPlan,
    Score,
    StudyJob,
    Trial,
    compare_studies,
    load_selection,
    run_studies,
)

THREADS = 4
TRAIN, TEST = np.arange(800), np.arange(800, 1000)
Data = tuple[NDArray[np.float64], NDArray[np.float64]]
Fold = tuple[xgb.QuantileDMatrix, xgb.QuantileDMatrix]


def matrices(data: Data, train: NDArray[np.int64], valid: NDArray[np.int64]) -> Fold:
    x, y = data
    fit = xgb.QuantileDMatrix(x[train], label=y[train], nthread=THREADS)
    return fit, xgb.QuantileDMatrix(x[valid], label=y[valid], ref=fit, nthread=THREADS)


def params(t: Trial) -> dict[str, object]:
    return {
        "objective": f"reg:{t.method}",
        "tree_method": "hist",
        "eval_metric": "rmse",
        "seed": t.seed,
        "nthread": THREADS,
        **t.params,
    }


def validate(t: Trial, folds: list[Fold]) -> Score:
    models = [xgb.Booster(params(t), cache=pair) for pair in folds]
    best, rounds = float("inf"), 0
    for r in range(1, 101):
        loss = 0.0
        for model, (train, valid) in zip(models, folds, strict=True):
            model.update(train, r - 1)
            loss += float(model.eval(valid, iteration=r - 1).rsplit(":", 1)[1]) / len(
                folds
            )
        if loss < best:
            best, rounds = loss, r
        elif r - rounds == 10:
            break
    return Score(best, rounds, r)


def refit(t: Trial, data: Data, rounds: int) -> float:
    train, test = matrices(data, TRAIN, TEST)
    model = xgb.train(params(t), train, num_boost_round=rounds)
    return float(model.eval(test).rsplit(":", 1)[1])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument(
        "--baseline-dir",
        type=Path,
        help="Run only the new method against this prior run",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    baseline, variant = "squarederror", "absoluteerror"
    if args.resume:
        try:
            methods, reference, prior = load_selection(args.out)
        except ValueError as error:
            parser.error(str(error))
        if reference != baseline or (args.baseline_only and methods != [baseline]):
            parser.error("Requested mode conflicts with the saved run")
        if args.baseline_dir and args.baseline_dir.resolve() != prior:
            parser.error("--baseline-dir conflicts with the saved run")
        args.baseline_only = methods == [baseline]
        args.baseline_dir = prior
    data = make_regression(n_samples=1000, n_features=10, random_state=0)
    folds = list(KFold(3, shuffle=True, random_state=42).split(TRAIN))
    job = StudyJob(
        dataset="regression",
        seed=42,
        data_hash=hashlib.sha256(b"".join(a.tobytes() for a in data)).hexdigest(),
        split_hash=hashlib.sha256(
            b"".join(a.tobytes() for pair in [(TRAIN, TEST), *folds] for a in pair)
        ).hexdigest(),
        prepare=lambda: data,
        make_cache=lambda d: [matrices(d, t, v) for t, v in folds],
        validate=validate,
        refit=refit,
    )
    prior = args.baseline_dir
    source = args.out if args.resume else prior
    plan = (
        ExperimentPlan.load(source / "plan.json")
        if source
        else ExperimentPlan.latin_hypercube(
            {
                "max_depth": lambda u: 4 + int(3 * u),
                "min_child_weight": lambda u: 10**u,
                "reg_lambda": lambda u: 10**u,
            }
        )
    )
    methods = [variant] if prior else [baseline, variant]
    run_studies(
        [job],
        plan=plan,
        methods=[baseline] if args.baseline_only else methods,
        baseline=baseline,
        baseline_dir=prior,
        output_dir=args.out,
        protocol={"metric": "rmse", "folds": 3, "rounds": 100, "patience": 10},
        threads_per_worker=THREADS,
        resume=args.resume,
    )
    if args.baseline_only:
        return
    print(
        compare_studies(
            (prior or args.out) / "results" / baseline, args.out / "results" / variant
        )
    )


if __name__ == "__main__":
    main()
