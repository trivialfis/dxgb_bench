"""Counterfactual residual data augmentation for XGBoost regression."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from xgboost import XGBRegressor

Variant = Literal["original", "proposed"]


@dataclass(frozen=True)
class Augmentation:
    ratio: float = 1.25
    max_features: int = 2
    amplitude: float = 0.7
    synthetic_weight: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.ratio) or self.ratio < 0:
            raise ValueError("ratio must be finite and nonnegative")
        if (
            not isinstance(self.max_features, (int, np.integer))
            or self.max_features < 1
        ):
            raise ValueError("max_features must be a positive integer")
        if not np.isfinite(self.amplitude) or self.amplitude < 0:
            raise ValueError("amplitude must be finite and nonnegative")
        if not np.isfinite(self.synthetic_weight) or self.synthetic_weight <= 0:
            raise ValueError("synthetic_weight must be finite and positive")


def _prediction_data(X, categories):
    if not categories:
        return X
    X = pd.DataFrame(X).copy(deep=False)
    for column, dtype in categories.items():
        X[column] = (
            X[column]
            .astype("category")
            .cat.set_categories(dtype.categories, ordered=dtype.ordered)
        )
    return X


@dataclass
class FitResult:
    baseline: XGBRegressor
    augmented: XGBRegressor
    features: tuple  # Ranked feature names before the per-variant selection.
    categories: dict
    gate_pvalue: float | None = None

    def prediction_data(self, X):
        """Align categorical levels to training. Unseen values become missing."""
        return _prediction_data(X, self.categories)

    @property
    def model(self) -> XGBRegressor:
        if self.gate_pvalue is not None and self.gate_pvalue >= 0.05:
            return self.baseline
        return self.augmented


def screen_features(
    X: pd.DataFrame,
    y: np.ndarray,
    residual: np.ndarray,
) -> dict[Variant, list]:
    """Rank perturbable columns for both variants using one training-only PC graph."""
    candidates: dict[Variant, list] = {"original": [], "proposed": []}
    # Fisher-Z needs continuous observations. Screen complete training cases only.
    numeric = X.select_dtypes(include="number").astype(float).reset_index(drop=True)
    numeric = numeric.loc[:, numeric.nunique() > 1].dropna()
    numeric = numeric.loc[:, numeric.nunique() > 1]
    if numeric.empty or len(numeric) < 4:
        return candidates
    r, target = residual[numeric.index], y[numeric.index]
    if np.ptp(r) == 0 or np.ptp(target) == 0:
        return candidates

    joint = np.column_stack((numeric, r, target))
    try:
        graph = pc(
            joint,
            alpha=0.05,
            indep_test="fisherz",
            uc_rule=0,
            uc_priority=0,
            show_progress=False,
        ).G.graph
    except np.linalg.LinAlgError:
        return candidates
    except ValueError as err:
        # causal-learn wraps singular Fisher-Z correlation matrices in ValueError.
        # Fisher-Z also needs sufficient rows for each conditioning set.
        if "singular" in str(err).lower() or str(err) == "math domain error":
            return candidates
        raise

    ranked = []
    for j, column in enumerate(numeric.columns):
        if graph[j, -2] or graph[-2, j]:
            continue
        corr, pvalue = pearsonr(numeric[column], r)
        # Original requires weak AND nonsignificant correlation; the proposal
        # excludes strong AND significant correlation.
        if abs(corr) >= 0.1 and pvalue <= 0.05:
            continue
        relevance = abs(pearsonr(numeric[column], target).statistic)
        ranked.append(
            (column, relevance - abs(corr), abs(corr) < 0.1 and pvalue > 0.05)
        )
    for name, _, original in sorted(ranked, key=lambda item: -item[1]):
        candidates["proposed"].append(name)
        if original:
            candidates["original"].append(name)
    return candidates


def _generate(
    X: pd.DataFrame,
    features: list,
    variant: Variant,
    config: Augmentation,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return synthetic features and their positional anchor indices."""
    n = len(X)
    m = int(n * config.ratio)
    if variant == "original":
        anchors = np.arange(m) % n
        columns = features[: config.max_features]
    else:
        anchors = rng.integers(n, size=m)
        columns = features
    synthetic = X.iloc[anchors].reset_index(drop=True)
    means = X[columns].mean().to_numpy()
    values = synthetic[columns].to_numpy(copy=True, dtype=float)
    if variant == "original":
        noise = rng.uniform(-config.amplitude, config.amplitude, size=(m, 1))
        values += noise * (values - means)
    else:
        for row in values:
            available = np.flatnonzero(~np.isnan(row))
            if available.size:
                count = rng.integers(1, min(config.max_features, available.size) + 1)
                selected = rng.choice(available, size=count, replace=False)
                noise = rng.uniform(-config.amplitude, config.amplitude, size=count)
                row[selected] += noise * (row[selected] - means[selected])
    synthetic[columns] = values
    return synthetic, anchors


def augment_regression(
    X: pd.DataFrame,
    y: np.ndarray,
    p: np.ndarray,
    predict: Callable,
    features: list,
    variant: Variant,
    config: Augmentation,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Append residual-labeled rows using predictions from the same fitted teacher."""
    if not len(features) or int(len(X) * config.ratio) == 0:
        return X, y, np.ones(len(X))
    synthetic, anchors = _generate(
        X, features, variant, config, np.random.default_rng(seed)
    )
    q = np.asarray(predict(synthetic), dtype=float)
    targets = y[anchors] + (q - p[anchors])
    weights = np.concatenate(
        (np.ones(len(X)), np.full(len(anchors), config.synthetic_weight))
    )
    return (
        pd.concat([X, synthetic], ignore_index=True),
        np.concatenate((y, targets)),
        weights,
    )


def _fit_pair(
    X: pd.DataFrame,
    y: np.ndarray,
    variant: Variant,
    config: Augmentation,
    params: dict,
    seed: int,
    validation_fraction: float,
) -> FitResult:
    eval_set = None
    if validation_fraction:
        X, X_stop, y, y_stop = train_test_split(
            X, y, test_size=validation_fraction, random_state=seed
        )
    X = X.reset_index(drop=True)
    categories = {}
    for column in X.select_dtypes(include=["object", "string", "category"]):
        X[column] = X[column].astype("category").cat.remove_unused_categories()
        categories[column] = X[column].dtype
    if validation_fraction:
        eval_set = [(_prediction_data(X_stop, categories), y_stop)]
    teacher = XGBRegressor(**deepcopy(params)).fit(
        X, y, eval_set=eval_set, verbose=False
    )
    if int(len(X) * config.ratio) == 0:
        return FitResult(teacher, teacher, (), categories)
    p = teacher.predict(X)
    features = screen_features(X, y, y - p)[variant]
    if not features:
        return FitResult(teacher, teacher, (), categories)
    combined, targets, weights = augment_regression(
        X, y, p, teacher.predict, features, variant, config, seed
    )
    student = XGBRegressor(**deepcopy(params)).fit(
        combined,
        targets,
        sample_weight=weights,
        eval_set=eval_set,
        verbose=False,
    )
    return FitResult(teacher, student, tuple(features), categories)


def fit_crda(
    X,
    y,
    *,
    variant: Variant,
    augmentation: Augmentation | None = None,
    xgb_params: dict | None = None,
    seed: int = 0,
    gate_folds: int | None = None,
    validation_fraction: float = 0.0,
) -> FitResult:
    """Fit a baseline and a fresh CRDA regressor on training rows.

    X may be a dense numeric matrix or a DataFrame with numeric and category
    columns. The original defaults to a 10-fold Wilcoxon selection gate and the
    proposal to raw augmentation. Pass gate_folds=0 to disable selection.
    A positive validation_fraction reserves real rows for early stopping in
    each fit. Access the selected estimator through result.model.
    """
    if variant not in ("original", "proposed"):
        raise ValueError("variant must be 'original' or 'proposed'")
    X = pd.DataFrame(X).reset_index(drop=True)
    if not X.columns.is_unique:
        raise ValueError("feature names must be unique")
    y = np.asarray(y, dtype=float)
    if y.shape != (len(X),) or not np.isfinite(y).all() or X.empty:
        raise ValueError("expected nonempty X and one finite regression target per row")
    params = {"tree_method": "hist", "enable_categorical": True, "random_state": seed}
    params.update(xgb_params or {})
    if params.setdefault("objective", "reg:squarederror") != "reg:squarederror":
        raise ValueError("CRDA regression requires reg:squarederror")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if validation_fraction:
        params.setdefault("early_stopping_rounds", 20)
    elif params.get("early_stopping_rounds") is not None:
        raise ValueError("early stopping requires a positive validation_fraction")

    # Use native floats for Fisher-Z and normalize XGBoost's missing sentinel
    # before computing means, correlations or numeric perturbations.
    cols = X.select_dtypes(include="number").columns
    X = X.astype(dict.fromkeys(cols, float))
    missing = params.get("missing")
    if missing is not None and not np.isnan(missing):
        X[cols] = X[cols].mask(X[cols] == missing)

    if augmentation is None:
        augmentation = Augmentation()
    folds = gate_folds
    if folds is None:
        folds = min(10, len(X)) if variant == "original" and len(X) >= 2 else 0
    if folds != 0 and not 2 <= folds <= len(X):
        raise ValueError("gate_folds must be 0 or between 2 and the number of rows")
    result = _fit_pair(X, y, variant, augmentation, params, seed, validation_fraction)
    if folds and result.baseline is not result.augmented:
        differences = []
        for train, valid in KFold(folds, shuffle=True, random_state=seed).split(X):
            pair = _fit_pair(
                X.iloc[train],
                y[train],
                variant,
                augmentation,
                params,
                seed,
                validation_fraction,
            )
            validation = pair.prediction_data(X.iloc[valid])
            baseline = mean_squared_error(y[valid], pair.baseline.predict(validation))
            augmented = mean_squared_error(y[valid], pair.augmented.predict(validation))
            differences.append(augmented - baseline)
        result.gate_pvalue = (
            float(wilcoxon(differences, alternative="less").pvalue)
            if np.any(differences)
            else 1.0
        )
    return result
