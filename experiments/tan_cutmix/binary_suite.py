"""Paired binary classification benchmark for native XGBoost and TAN-labeled CutMix.

Run from dxgb_bench: python experiments/tan_cutmix/binary_suite.py --offline
Use --list for dataset names. Each method exhausts its configured grid. Select
boosting rounds by pooled real-fold log loss with patience 10. Only the two
selected models are refit on all learning rows and scored on the real holdout.
Checkpoints are per dataset/seed. The CSV report covers the requested run.
"""

import argparse
import json
import threading
from itertools import product
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import tuned_suite as suite
import xgboost as xgb
from dxgb_bench.datasets.public import DATASETS, DEFAULT_CACHE, PublicDatasetPipeline
from dxgb_bench.datasets.public.storage import file_lock, sha256, write_json

BINARY = [
    name
    for name, spec in DATASETS.items()
    if spec.task == "classification" and spec.classes == 2
]
PATIENCE = 10


def synthetic_pool(part, bins, alpha, ratio, seed):
    X, y, _, _ = part
    teacher = suite.TAN.fit(X, y, n_classes=2, bins=bins, alpha=alpha)
    synthetic = suite.cutmix(X, max(1, round(ratio * len(X))), seed=seed)
    return synthetic, teacher.predict_proba(synthetic)


def synthetic_prefix(pool, n_real, ratio):
    size = max(1, round(ratio * n_real))
    X, q = pool
    return X.iloc[:size], q[:size]


def tune(parts, pools, config, grid, params, jobs, state, path):
    """Try every pending tree setting for this augmentation configuration."""
    done = [r["tree"] for r in state["trials"] if r["augmentation"] == config]
    pending = [
        dict(zip(grid, values, strict=True)) for values in product(*grid.values())
    ]
    pending = [t for t in pending if t not in done]
    if not pending:
        return
    print(f"  {config or 'baseline'}: {len(pending)} pending tree settings", flush=True)
    local = threading.local()
    checkpoint = threading.Lock()
    study = optuna.create_study(direction="minimize")
    for tree in pending:
        study.enqueue_trial(tree)

    def objective(trial):
        tree = {
            key: trial.suggest_categorical(key, choices)
            for key, choices in grid.items()
        }
        # Boosters and matrices are private to each concurrent worker. The teacher
        # and CutMix draws are fixed across the candidate trees for this fold.
        if not hasattr(local, "folds"):
            local.folds = []
            for i, part in enumerate(parts):
                sample = (
                    synthetic_prefix(pools[i], len(part[0]), config["ratio"])
                    if config
                    else None
                )
                beta = config["beta"] if config else 0.0
                local.folds.append(
                    suite.matrices(part, sample, beta, params["nthread"])
                )
        score, rounds = suite.select_rounds(local.folds, dict(params, **tree), PATIENCE)
        with checkpoint:
            state["trials"].append(
                dict(augmentation=config, tree=tree, cv_logloss=score, rounds=rounds)
            )
            write_json(path, state)
        return score

    # n_trials is the exact number of queued Cartesian-product entries left on resume.
    study.optimize(objective, n_trials=len(pending), n_jobs=min(jobs, len(pending)))
    actual = [r["tree"] for r in state["trials"] if r["augmentation"] == config]
    if sorted(tuple(t[k] for k in grid) for t in actual) != sorted(
        product(*grid.values())
    ):
        raise RuntimeError(
            "Optuna did not complete the requested tree grid exactly once"
        )


def evaluate(data, args, seed, protocol, path):
    config = dict(
        protocol,
        dataset=data.spec.name,
        source=data.metadata["source_sha256"],
        seed=seed,
    )
    state = (
        json.loads(path.read_text())
        if path.exists()
        else dict(config=config, trials=[])
    )
    if state["config"] != config:
        raise ValueError(
            f"Configuration mismatch at {path}. Choose a separate output directory."
        )
    if "heldout" in state:
        return state["heldout"]
    learn, test, inner = suite.partitions(data, args.folds, seed)
    X = (
        data.X
        if isinstance(data.X, pd.DataFrame)
        else pd.DataFrame(data.X, columns=data.feature_names)
    )
    parts = [suite.split_frames(X, data.y, tr, va) for tr, va in inner]
    params = dict(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        max_cat_to_onehot=int(np.iinfo(np.uint32).max),
        nthread=args.threads,
        learning_rate=args.learning_rate,
        seed=seed,
    )
    grid = protocol["tree_grid"]
    tune(parts, None, None, grid, params, args.jobs, state, path)
    n_trees = int(np.prod([len(v) for v in grid.values()]))
    for bins, alpha in product(args.bins, args.alphas):
        pools = None
        for ratio, beta in product(args.ratios, args.betas):
            aug = dict(bins=bins, alpha=alpha, ratio=ratio, beta=beta)
            if sum(r["augmentation"] == aug for r in state["trials"]) == n_trees:
                continue
            if pools is None:
                pools = [
                    synthetic_pool(part, bins, alpha, max(args.ratios), seed + i)
                    for i, part in enumerate(parts)
                ]
            tune(parts, pools, aug, grid, params, args.jobs, state, path)
        del pools
    del parts

    def winner(augmented):
        return min(
            (
                r
                for r in state["trials"]
                if (r["augmentation"] is not None) == augmented
            ),
            key=lambda r: (r["cv_logloss"], r["rounds"], json.dumps(r, sort_keys=True)),
        )

    winners = {"baseline": winner(False), "tan_cutmix": winner(True)}
    part = suite.split_frames(X, data.y, learn, test)
    result = {}
    for method, best in winners.items():
        aug = best["augmentation"]
        sample = None
        if aug:
            pool = synthetic_pool(
                part, aug["bins"], aug["alpha"], max(args.ratios), seed
            )
            sample = synthetic_prefix(pool, len(learn), aug["ratio"])
        train, valid = suite.matrices(
            part, sample, aug["beta"] if aug else 0, args.threads
        )
        booster = xgb.train(
            dict(params, **best["tree"]), train, num_boost_round=best["rounds"]
        )
        result[method] = dict(
            best,
            logloss=suite.loss(booster, valid, best["rounds"] - 1),
            accuracy=float(np.mean((booster.predict(valid) >= 0.5) == part[3])),
        )
        del train, valid, booster
    state["heldout"] = result
    write_json(path, state)
    return result


def report(rows, output):
    table = pd.DataFrame(rows).groupby("dataset", sort=False).mean(numeric_only=True)
    table["logloss_reduction"] = table.baseline_logloss - table.tan_cutmix_logloss
    table["accuracy_change_pp"] = 100 * (
        table.tan_cutmix_accuracy - table.baseline_accuracy
    )
    # Publish an entire snapshot after each completed dataset.
    with file_lock(output / "report.lock"):
        tmp = output / "heldout-datasets.csv.tmp"
        table.to_csv(tmp)
        tmp.replace(output / "heldout-datasets.csv")
    for col in ["logloss_reduction", "accuracy_change_pp"]:
        delta = table[col]
        print(
            f"{col}: mean {delta.mean():+.5f} over {len(delta)} datasets, "
            f"{(delta > 0).sum()} wins / {(delta == 0).sum()} ties / {(delta < 0).sum()} losses",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--list", action="store_true")
    p.add_argument("--datasets", nargs="+", choices=BINARY, default=BINARY)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--output", type=Path, default=Path("tan-cutmix-binary-results"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument(
        "--jobs", type=int, default=2, help="concurrent Optuna tuning trials"
    )
    p.add_argument(
        "--threads", "--nthread", type=int, default=4, help="XGBoost threads per fit"
    )
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 6])
    p.add_argument("--child-weights", type=float, nargs="+", default=[1, 10])
    p.add_argument("--lambdas", type=float, nargs="+", default=[1, 10])
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--bins", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--alphas", type=float, nargs="+", default=[1.0])
    p.add_argument("--ratios", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--betas", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    args = p.parse_args()
    if args.list:
        print("\n".join(args.datasets))
        return
    if (
        min(args.jobs, args.threads, *args.depths) < 1
        or min(args.bins) < 2
        or args.folds < 2
        or not 0 < args.learning_rate <= 1
        or not all(0 < b <= 1 for b in args.betas)
        or not all(np.isfinite(v) and v > 0 for v in args.alphas + args.ratios)
        or not all(np.isfinite(v) and v >= 0 for v in args.child_weights + args.lambdas)
        or not all(0 <= s < 2**32 for s in args.seeds)
    ):
        p.error("Invalid search grid, seed, or thread/fold count.")
    for key in (
        "datasets",
        "seeds",
        "depths",
        "child_weights",
        "lambdas",
        "bins",
        "alphas",
        "ratios",
        "betas",
    ):
        setattr(args, key, list(dict.fromkeys(getattr(args, key))))
    grid = dict(
        max_depth=args.depths,
        min_child_weight=args.child_weights,
        reg_lambda=args.lambdas,
    )
    protocol = dict(
        tree_grid=grid,
        learning_rate=args.learning_rate,
        bins=args.bins,
        alphas=args.alphas,
        ratios=args.ratios,
        betas=args.betas,
        folds=args.folds,
        threads=args.threads,
        patience=PATIENCE,
        implementation=[
            sha256(Path(f))
            for f in [
                __file__,
                suite.__file__,
                suite.checkout / "tan_cutmix/teacher.py",
                suite.checkout / "tan_cutmix/student.py",
                xgb.build_info()["libxgboost"],
            ]
        ],
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pipeline = PublicDatasetPipeline(args.cache_dir)
    rows = []
    for name in args.datasets:
        data = pipeline.ensure(name, offline=args.offline)
        for seed in args.seeds:
            path = args.output / name / f"{seed}.json"
            print(f"{name} seed={seed}", flush=True)
            with file_lock(path.with_suffix(".lock")):
                result = evaluate(data, args, seed, protocol, path)
            row = {
                f"{method}_{metric}": r[metric]
                for method, r in result.items()
                for metric in ("logloss", "accuracy")
            }
            rows.append(dict(dataset=name, **row))
            print(row, flush=True)
        report(rows, args.output)


if __name__ == "__main__":
    main()
