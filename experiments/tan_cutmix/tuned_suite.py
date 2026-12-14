"""Compare tuned native XGBoost and TAN-CutMix on public classification datasets.

Run from dxgb_bench: python experiments/tan_cutmix/tuned_suite.py --datasets breast_cancer car_evaluation --offline
"""

import argparse
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from dxgb_bench.datasets.public import DATASETS, DEFAULT_CACHE, PublicDatasetPipeline
from dxgb_bench.datasets.public.storage import file_lock, sha256, write_json
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split

checkout = Path(
    os.environ.get("TAN_XGBOOST_ROOT", Path(__file__).resolve().parents[3] / "xgboost")
)
sys.path.insert(0, str(checkout))
from tan_cutmix import TAN, cutmix, training_matrix  # noqa: E402

SUITE = [name for name, spec in DATASETS.items() if spec.task == "classification"]


def partitions(data, folds, seed):
    rows = np.arange(len(data.y))
    kind = data.spec.split_kind
    if kind == "predefined":
        return (
            rows[data.split != 2],
            rows[data.split == 2],
            [(rows[data.split == 0], rows[data.split == 1])],
        )
    if kind == "official_test":
        learn, test = rows[data.split != 2], rows[data.split == 2]
    elif kind == "blocked":
        learn, test = np.split(rows, [len(rows) * 4 // 5])
    elif kind == "stratified":
        learn, test = train_test_split(
            rows, test_size=0.2, stratify=data.y, random_state=seed
        )
    else:
        raise ValueError(f"Unhandled classification split {kind}")
    if kind == "blocked":
        inner = TimeSeriesSplit(folds).split(learn)
    else:
        inner = StratifiedKFold(folds, shuffle=True, random_state=seed).split(
            learn, data.y[learn]
        )
    return learn, test, [(learn[i], learn[j]) for i, j in inner]


def split_frames(frame, y, train, valid):
    X = frame.iloc[train].reset_index(drop=True)
    V = frame.iloc[valid].reset_index(drop=True)
    for name in X.select_dtypes(include="category"):
        X[name] = X[name].cat.remove_unused_categories()
        V[name] = V[name].cat.set_categories(X[name].cat.categories)
    return X, y[train], V, y[valid]


def synthesize(X, y, k, bins, args, seed):
    teacher = TAN.fit(X, y, n_classes=k, bins=bins, alpha=args.alpha)
    S = cutmix(X, max(1, round(len(X) * args.ratio)), seed=seed)
    return S, teacher.predict_proba(S)


def matrices(part, synthetic, beta, threads):
    X, y, V, v = part
    kw = dict(nthread=threads, enable_categorical=True)
    train = (
        xgb.QuantileDMatrix(X, label=y, **kw)
        if synthetic is None
        else training_matrix(X, y, *synthetic, beta=beta, threads=threads)
    )
    return train, xgb.QuantileDMatrix(V, label=v, ref=train, **kw)


def loss(model, valid, iteration):
    value = float(model.eval_set([(valid, "valid")], iteration).rsplit(":", 1)[1])
    if not np.isfinite(value):
        raise ValueError("Nonfinite validation loss")
    return value


def select_rounds(folds, params, patience):
    models = [xgb.Booster(params, cache=[t, v]) for t, v in folds]
    sizes = [v.num_row() for _, v in folds]
    best, best_round, step = np.inf, 0, 0
    while step - best_round < patience:
        losses = []
        for model, (t, v) in zip(models, folds, strict=True):
            model.update(t, step)
            losses.append(loss(model, v, step))
        step += 1
        pooled = float(np.average(losses, weights=sizes))
        if pooled < best:
            best, best_round = pooled, step
    return best, best_round


def experiment(data, args, path, config):
    frame = (
        data.X
        if isinstance(data.X, pd.DataFrame)
        else pd.DataFrame(data.X, columns=data.feature_names)
    )
    y, k = data.y, data.spec.classes
    learn, test, inner = partitions(data, args.folds, args.seed)
    copies = 1 if k == 2 else k
    print(
        f"{data.spec.name}: {len(learn)} real training rows, up to "
        f"{copies * max(1, round(len(learn) * args.ratio)):,} weighted synthetic rows at refit",
        flush=True,
    )
    state = (
        json.loads(path.read_text())
        if path.exists()
        else dict(config=config, trials=[])
    )
    if state["config"] != config:
        raise ValueError(
            f"Configuration changed at {path}. Use a different output directory."
        )
    if "heldout" in state:
        return state["heldout"]
    base = dict(
        tree_method="hist",
        nthread=args.threads,
        seed=args.seed,
        learning_rate=args.learning_rate,
        max_cat_to_onehot=int(np.iinfo(np.uint32).max),
    )
    if k == 2:
        base.update(objective="binary:logistic", eval_metric="logloss")
    else:
        base.update(objective="multi:softprob", eval_metric="mlogloss", num_class=k)
    parts = [split_frames(frame, y, tr, va) for tr, va in inner]
    trees = [
        dict(max_depth=d, min_child_weight=w, reg_lambda=l)
        for d, w, l in product(args.depths, args.child_weights, args.lambdas)
    ]
    for bins in [None, *args.bins]:
        synthetic = None
        for beta in [0.0] if bins is None else args.betas:
            completed = [
                r["tree"]
                for r in state["trials"]
                if (r["bins"], r["beta"]) == (bins, beta)
            ]
            todo = [t for t in trees if t not in completed]
            if not todo:
                continue
            if bins is not None and synthetic is None:
                synthetic = [
                    synthesize(X, Y, k, bins, args, args.seed + i)
                    for i, (X, Y, _, _) in enumerate(parts)
                ]
            folds = [
                matrices(
                    part,
                    None if synthetic is None else synthetic[i],
                    beta,
                    args.threads,
                )
                for i, part in enumerate(parts)
            ]
            for tree in todo:
                score, rounds = select_rounds(folds, dict(base, **tree), args.patience)
                state["trials"].append(
                    dict(
                        tree=tree, bins=bins, beta=beta, cv_logloss=score, rounds=rounds
                    )
                )
                write_json(path, state)
            del folds
        del synthetic
    del parts
    result = {}
    part = split_frames(frame, y, learn, test)
    for name, aug in [("baseline", False), ("tan_cutmix", True)]:
        best = min(
            (t for t in state["trials"] if (t["bins"] is not None) == aug),
            key=lambda t: (t["cv_logloss"], t["rounds"]),
        )
        sample = (
            synthesize(part[0], part[1], k, best["bins"], args, args.seed)
            if aug
            else None
        )
        t, v = matrices(part, sample, best["beta"], args.threads)
        model = xgb.train(dict(base, **best["tree"]), t, num_boost_round=best["rounds"])
        p = model.predict(v)
        predicted = p.argmax(axis=1) if k > 2 else (p >= 0.5)
        result[name] = dict(
            best,
            logloss=loss(model, v, best["rounds"] - 1),
            accuracy=float(np.mean(predicted == part[3])),
        )
        del t, v, model, sample
    state["heldout"] = result
    write_json(path, state)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--list", action="store_true")
    choice.add_argument("--datasets", nargs="+", choices=SUITE)
    p.add_argument("--output", type=Path, default=Path("tan-cutmix-results"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 6])
    p.add_argument("--child-weights", type=float, nargs="+", default=[1, 10])
    p.add_argument("--lambdas", type=float, nargs="+", default=[1, 10])
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--bins", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5])
    p.add_argument("--ratio", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=1.0)
    args = p.parse_args()
    if args.list:
        for name in SUITE:
            print(name, DATASETS[name].classes, "classes")
        return
    if (
        args.folds < 2
        or min(args.bins) < 2
        or min(args.threads, args.patience, *args.depths) < 1
        or not 0 < args.learning_rate <= 1
        or not all(0 < b <= 1 for b in args.betas)
        or not all(np.isfinite(x) and x > 0 for x in [args.ratio, args.alpha])
        or not all(np.isfinite(x) and x >= 0 for x in args.child_weights + args.lambdas)
    ):
        p.error("Invalid training or augmentation parameters")
    protocol = {
        k: v
        for k, v in vars(args).items()
        if k not in {"list", "datasets", "cache_dir", "output", "offline"}
    }
    protocol["implementation"] = [
        sha256(f)
        for f in (
            Path(__file__),
            checkout / "tan_cutmix/teacher.py",
            checkout / "tan_cutmix/student.py",
            Path(xgb.build_info()["libxgboost"]),
        )
    ]
    pipeline = PublicDatasetPipeline(args.cache_dir)
    for name in dict.fromkeys(args.datasets):
        data = pipeline.ensure(name, offline=args.offline)
        path = args.output / name / f"{args.seed}.json"
        with file_lock(path.with_suffix(".lock")):
            result = experiment(
                data,
                args,
                path,
                dict(protocol, dataset=name, source=data.metadata["source_sha256"]),
            )
        print(
            name,
            {
                m: {key: r[key] for key in ("logloss", "accuracy")}
                for m, r in result.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
