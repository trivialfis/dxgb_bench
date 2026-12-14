"""Compare CRDA variants on identical held-out regression folds."""

import argparse

import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

from .regression import Augmentation, fit_crda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="CSV with one observation per row")
    parser.add_argument("--target", help="target column (default: last column)")
    parser.add_argument("--folds", type=int, default=5, help="outer evaluation folds")
    parser.add_argument(
        "--gate-folds", type=int, help="inner selection folds; 0 disables the gate"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.0,
        help="real training fraction reserved for early stopping",
    )
    parser.add_argument("--ratio", type=float, default=1.25)
    parser.add_argument("--max-features", type=int, default=2)
    parser.add_argument("--amplitude", type=float, default=0.7)
    parser.add_argument("--synthetic-weight", type=float, default=1.0)
    args = parser.parse_args()

    X = pd.read_csv(args.csv)
    y = X.pop(args.target or X.columns[-1]).to_numpy(dtype=float)
    config = Augmentation(
        args.ratio, args.max_features, args.amplitude, args.synthetic_weight
    )
    records = []
    splits = KFold(args.folds, shuffle=True, random_state=args.seed)
    for fold, (train, test) in enumerate(splits.split(X), 1):
        for variant in ("original", "proposed"):
            result = fit_crda(
                X.iloc[train],
                y[train],
                variant=variant,
                augmentation=config,
                xgb_params={"n_estimators": args.rounds},
                seed=args.seed,
                gate_folds=args.gate_folds,
                validation_fraction=args.validation_fraction,
            )
            validation = result.prediction_data(X.iloc[test])
            baseline = mean_squared_error(y[test], result.baseline.predict(validation))
            raw = mean_squared_error(y[test], result.augmented.predict(validation))
            selected = baseline if result.model is result.baseline else raw
            records.append(
                {
                    "fold": fold,
                    "variant": variant,
                    "baseline_mse": baseline,
                    "augmented_mse": raw,
                    "selected_mse": selected,
                    "eligible_features": len(result.features),
                    "gate_pvalue": result.gate_pvalue,
                }
            )
    print(pd.DataFrame(records).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
