"""Run CPU hist fission experiments with the patched XGBoost in the active environment."""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split

METHODS = ("fisher", "onehot", "random", "noisy_order", "fission")
DATASETS = (
    "ames_housing",
    "automobile",
    "diamonds",
    "fiat_500",
    "healthcare_insurance",
    "student_performance",
)
HIGH_CARD = ("kick_price", "airlines_length")
ROOT = Path(__file__).resolve().parent


def params(method, seed, sigma=1.0):
    return dict(
        tree_method="hist",
        device="cpu",
        objective="reg:squarederror",
        nthread=1,
        cat_partition_method="fisher" if method == "onehot" else method,
        max_cat_to_onehot=2**31 - 1 if method == "onehot" else 1,
        cat_fission_sigma=sigma,
        seed=seed,
    )


def stump(seed):
    rng = np.random.default_rng(seed)
    k, m = 64, 16
    category = np.repeat(np.arange(k), m)
    noise = rng.normal(size=k * m)
    d = xgb.DMatrix(category[:, None], feature_types=["c"], nthread=1)
    rows = []
    for effect in (0.0, 0.5):
        truth = np.where(category < k // 2, -effect, effect)
        y = truth + noise
        d.set_label(y)
        # Within-category variance uses only training residuals and removes category means.
        estimated = np.sqrt(np.var(y.reshape(k, m), axis=1, ddof=1).mean())
        variants = [(method, "known", 1.0) for method in METHODS]
        variants += [
            ("fission", tag, scale)
            for tag, scale in [("under", 0.5), ("over", 2.0), ("estimated", estimated)]
        ]
        for method, calibration, sigma in variants:
            p = params(method, seed, sigma)
            p.update(
                max_depth=1,
                learning_rate=1,
                base_score=0,
                reg_lambda=0,
                max_cat_threshold=k,
            )
            model = xgb.train(p, d, 1)
            root = json.loads(model.get_dump(dump_format="json", with_stats=True)[0])
            pred = model.predict(d)
            groups = model.predict(d, pred_leaf=True)
            true_fit = np.zeros_like(truth)
            for group in np.unique(groups):
                mask = groups == group
                true_fit[mask] = truth[mask].mean()
            rows.append(
                dict(
                    seed=seed,
                    effect=effect,
                    method=method,
                    calibration=calibration,
                    sigma=sigma,
                    selection_gain=root.get("gain", 0.0) / 2,
                    refit_gain=((y - y.mean()) ** 2 - (y - pred) ** 2).sum() / 2,
                    population_mse=np.mean((truth - pred) ** 2),
                    grouping_fraction=np.mean(true_fit**2) / effect**2
                    if effect
                    else None,
                )
            )
    return rows


def competition(seed):
    rows = []
    n, total = 1024, 5120
    for signal, (k, distractors, skew) in product(
        ("numeric", "dense", "sparse"),
        [
            (64, 0, False),
            (64, 1, False),
            (64, 16, False),
            (256, 16, False),
            (256, 16, True),
        ],
    ):
        # Reset each time so each seed has the same signal, errors and first distractor.
        rng = np.random.default_rng(seed)
        if signal == "numeric":
            feature = rng.uniform(-1, 1, total)
            truth = np.where(feature > 0, 0.2, -0.2)
        else:
            levels = 32 if signal == "dense" else 16
            feature = rng.integers(levels, size=total)
            truth = (
                np.where(feature < 16, 0.35, -0.35)
                if signal == "dense"
                else 0.9 * (feature == 0)
            )
        y = truth + rng.normal(size=total)
        features = [feature]
        probability = 1 / np.arange(1, k + 1, dtype=float) if skew else np.ones(k)
        for _ in range(distractors):
            features.append(rng.choice(k, total, p=probability / probability.sum()))
        x = np.column_stack(features)
        types = ["q" if signal == "numeric" else "c"] + ["c"] * distractors
        train = xgb.DMatrix(x[:n], label=y[:n], feature_types=types, nthread=1)
        test = xgb.DMatrix(x[n:], feature_types=types, nthread=1)
        for method in METHODS:
            p = params(method, seed)
            p.update(max_depth=3, max_cat_threshold=k, learning_rate=0.1)
            model = xgb.train(p, train, 40)
            pred = model.predict(test)
            root = json.loads(model[0].get_dump(dump_format="json")[0])
            rows.append(
                dict(
                    seed=seed,
                    signal=signal,
                    cardinality=k,
                    distractors=distractors,
                    skew=skew,
                    method=method,
                    root_correct=root.get("split") == "f0",
                    mse=np.mean((y[n:] - pred) ** 2),
                    signal_mse=np.mean((truth[n:] - pred) ** 2),
                )
            )
    return rows


def real_data(name):
    cache = Path(
        os.environ.get(
            "DXGB_BENCH_DATASET_CACHE",
            Path.home() / ".cache" / "dxgb_bench" / "datasets",
        )
    )
    if name in HIGH_CARD:
        # Construct regression tasks using recorded outcomes and pre-outcome features.
        if name == "kick_price":
            source, target = "kick", "VehBCost"
            columns = [
                "Auction",
                "VehYear",
                "VehicleAge",
                "Make",
                "Model",
                "Trim",
                "SubModel",
                "Color",
                "Transmission",
                "WheelType",
                "VehOdo",
                "Nationality",
                "Size",
                "VNST",
            ]
        else:
            source, target = "airlines", "Length"
            columns = ["Airline", "AirportFrom", "AirportTo", "DayOfWeek", "Time"]
        frame = pd.read_parquet(
            cache / source / "X.parquet", columns=[*columns, target]
        )
        frame = frame.dropna(subset=[target]).sample(n=30000, random_state=7341)
        x, y = frame[columns], frame[target].to_numpy()
    else:
        x = pd.read_parquet(cache / name / "X.parquet")
        y = np.load(cache / name / "y.npy").reshape(-1)
    return x, y


def matrix(x, y, idx):
    return xgb.DMatrix(x.iloc[idx], label=y[idx], enable_categorical=True, nthread=1)


def fold_data(x, y, fold):
    learn, test = list(KFold(5, shuffle=True, random_state=7341).split(y))[fold]
    fit, valid = train_test_split(learn, test_size=0.2, random_state=39 + fold)
    return fit, test, *(matrix(x, y, idx) for idx in (fit, valid, test, learn))


def real(job):
    name, fold = job
    x, y = real_data(name)
    fit, test, df, dv, dt, dl = fold_data(x, y, fold)
    seed = 1900 + fold
    # Cross-fitted residuals from a fixed training-only pilot calibrate the noise scale.
    sq_err = []
    for tr, va in KFold(3, shuffle=True, random_state=41).split(fit):
        pilot = xgb.train(
            dict(params("fisher", seed), max_depth=3, learning_rate=0.1),
            matrix(x, y, fit[tr]),
            80,
        )
        sq_err.extend((pilot.predict(matrix(x, y, fit[va])) - y[fit[va]]) ** 2)
    sigma = float(np.sqrt(np.mean(sq_err)))
    rows = []
    for method in np.random.default_rng(seed).permutation(METHODS):
        best = None
        caps = (64, 2048) if name in HIGH_CARD and method != "onehot" else (64,)
        for depth, reg, cap in product((3, 6), (1.0, 10.0), caps):
            p = dict(
                params(method, seed, sigma),
                max_depth=depth,
                reg_lambda=reg,
                learning_rate=0.1,
                max_cat_threshold=cap,
            )
            model = xgb.train(
                p,
                df,
                200,
                evals=[(dv, "valid")],
                verbose_eval=False,
                early_stopping_rounds=15,
            )
            if best is None or model.best_score < best[0]:
                best = model.best_score, model.best_iteration + 1, p
        score, rounds, p = best
        start = perf_counter()
        model = xgb.train(p, dl, rounds)
        train_seconds = perf_counter() - start
        pred = model.predict(dt)
        rows.append(
            dict(
                dataset=name,
                cap=p["max_cat_threshold"],
                fold=fold,
                method=str(method),
                sigma=sigma,
                depth=p["max_depth"],
                reg_lambda=p["reg_lambda"],
                rounds=rounds,
                validation_rmse=score,
                n_test=len(test),
                test_sse=float(np.sum((pred.astype(float) - y[test]) ** 2)),
                train_seconds=train_seconds,
            )
        )
    return rows


def sensitivity(job):
    name, fold, output = job
    # Reuse hyperparameters selected on the inner validation set in the primary run.
    suite = "high_card" if name in HIGH_CARD else "real"
    runs = pd.read_json(output / (suite + ".jsonl.gz"), lines=True)
    old = runs[
        (runs.dataset == name) & (runs.fold == fold) & (runs.method == "fission")
    ].iloc[0]
    x, y = real_data(name)
    _, test, df, dv, dt, dl = fold_data(x, y, fold)
    best = None
    for multiplier in (0.25, 0.5, 1.0, 2.0):
        p = dict(
            params("fission", 1900 + fold, multiplier * old.sigma),
            max_depth=int(old.depth),
            reg_lambda=old.reg_lambda,
            max_cat_threshold=int(old.get("cap", 64)),
            learning_rate=0.1,
        )
        model = xgb.train(
            p,
            df,
            200,
            evals=[(dv, "valid")],
            verbose_eval=False,
            early_stopping_rounds=15,
        )
        if best is None or model.best_score < best[0]:
            best = model.best_score, model.best_iteration + 1, p, multiplier
    score, rounds, p, multiplier = best
    pred = xgb.train(p, dl, rounds).predict(dt)
    return [
        dict(
            dataset=name,
            fold=fold,
            multiplier=multiplier,
            rounds=rounds,
            validation_rmse=score,
            test_sse=float(np.sum((pred.astype(float) - y[test]) ** 2)),
            n_test=len(test),
        )
    ]


def timing(name):
    x, y = real_data(name)
    d = matrix(x, y, np.arange(len(y)))
    runs = []
    for repeat in range(6):
        for method in np.random.default_rng(repeat).permutation(METHODS):
            p = dict(
                params(method, 19, np.std(y)),
                max_depth=4,
                reg_lambda=1,
                max_cat_threshold=64,
                learning_rate=0.1,
            )
            start = perf_counter()
            xgb.train(p, d, 100)
            elapsed = perf_counter() - start
            if repeat:  # warm up all five methods before taking measurements
                runs.append(
                    dict(dataset=name, method=method, seconds=elapsed, repeat=repeat)
                )
    return runs


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "suite",
        choices=["stump", "competition", "real", "high_card", "sensitivity", "timing"],
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    # Fail immediately if the imported library silently ignores the new parameter.
    d = xgb.DMatrix(
        np.array([[0.0], [1.0]]), label=[0.0, 1.0], feature_types=["c"], nthread=1
    )
    if (
        '"cat_partition_method":"fission"'
        not in xgb.train(params("fission", 0), d, 1).save_config()
    ):
        raise RuntimeError("Load the XGBoost build with CPU category fission")
    func, jobs = {
        "stump": (stump, range(500)),
        "competition": (competition, range(20)),
        "real": (real, product(DATASETS, range(5))),
        "high_card": (real, product(HIGH_CARD, range(5))),
        "sensitivity": (
            sensitivity,
            product((*DATASETS, *HIGH_CARD), range(5), [args.output]),
        ),
        "timing": (timing, ["ames_housing", "kick_price"]),
    }[args.suite]
    args.output.mkdir(exist_ok=True, parents=True)
    target = args.output / (args.suite + ".jsonl.gz")
    temp = target.with_suffix(".tmp")
    with ProcessPoolExecutor(args.workers) as pool, gzip.open(temp, "wt") as out:
        for results in pool.map(func, jobs):
            for row in results:
                out.write(json.dumps(row, allow_nan=False) + "\n")
    temp.replace(target)


if __name__ == "__main__":
    main()
