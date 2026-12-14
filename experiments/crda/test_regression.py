import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
from xgboost.callback import EarlyStopping

from . import Augmentation, fit_crda
from . import regression as crda


@pytest.mark.parametrize("variant", ["original", "proposed"])
def test_perturbation(variant):
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    X.loc[::4, "b"] = np.nan
    X["group"] = pd.Categorical(["x", "y"] * 40)
    config = Augmentation()
    synth, anchors = crda._generate(X, list("abc"), variant, config, rng)
    source = X.iloc[anchors].reset_index(drop=True)
    pd.testing.assert_frame_equal(synth[["group", "d"]], source[["group", "d"]])
    assert synth.isna().equals(source.isna())
    cols = list("abc")
    # Divide out the centered feature value to recover the random factor.
    noise = (synth[cols] - source[cols]) / (source[cols] - X[cols].mean())
    assert noise.abs().max().max() <= config.amplitude
    if variant == "original":
        np.testing.assert_array_equal(anchors, np.arange(100) % len(X))
        valid = noise.b.notna()
        np.testing.assert_allclose(noise.a[valid], noise.b[valid])
        assert (noise.c == 0).all()
    else:
        changed = noise.fillna(0) != 0
        assert changed.sum(axis=1).between(1, 2).all()
        assert changed.any().all()
        both = changed.a & changed.c
        assert both.any() and (noise.a[both] != noise.c[both]).all()


@pytest.mark.parametrize("variant", ["original", "proposed"])
def test_training_targets_and_gate(monkeypatch, variant):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(180, 4)), columns=list("abcd"))
    X["id"] = pd.Categorical(np.arange(len(X)) % 4)
    X["b"] = X.b.astype("Float64")
    X.loc[::19, "b"] = pd.NA
    X.loc[::17, "a"] = -999
    y = X.c.to_numpy() + rng.normal(size=len(X))
    seen = []
    original_fit = XGBRegressor.fit

    def capture_fit(model, data, target, **kwargs):
        seen.append((model, data, target, kwargs.get("sample_weight")))
        return original_fit(model, data, target, **kwargs)

    monkeypatch.setattr(XGBRegressor, "fit", capture_fit)
    config = Augmentation(synthetic_weight=0.5)
    result = fit_crda(
        X,
        y,
        variant=variant,
        augmentation=config,
        seed=12,
        gate_folds=3,
        xgb_params={"max_depth": 2, "n_estimators": 12, "n_jobs": 2, "missing": -999},
    )
    assert result.baseline is not result.augmented
    assert result.gate_pvalue is not None
    _, real, _, _ = seen[0]
    _, combined, target, weight = seen[1]
    assert np.array_equal(real.a.isna(), X.a == -999)
    synthetic, anchors = crda._generate(
        real, list(result.features), variant, config, np.random.default_rng(12)
    )
    pd.testing.assert_frame_equal(
        synthetic, combined.iloc[len(real) :].reset_index(drop=True)
    )
    pred = result.baseline.predict
    np.testing.assert_allclose(
        target[len(X) :],
        y[anchors] + (pred(synthetic).astype(float) - pred(real)[anchors]),
    )
    np.testing.assert_equal(weight[: len(X)], 1.0)
    np.testing.assert_equal(weight[len(X) :], 0.5)
    # Original rows and all descendants of each fold come exclusively from train.
    folds = KFold(3, shuffle=True, random_state=12).split(X)
    for (train, _), teacher, student in zip(folds, seen[2::2], seen[3::2], strict=True):
        np.testing.assert_array_equal(teacher[2], y[train])
        np.testing.assert_array_equal(student[2][: len(train)], y[train])


def test_early_stopping_uses_real_validation_rows():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(180, 4)))
    y = X[0].to_numpy() + rng.normal(size=len(X))
    callback = EarlyStopping(rounds=2)
    result = fit_crda(
        X,
        y,
        variant="proposed",
        validation_fraction=0.2,
        xgb_params={"callbacks": [callback], "n_estimators": 12, "n_jobs": 2},
    )
    assert result.augmented is not result.baseline
    assert callback.stopping_history == {}
    for model in (result.baseline, result.augmented):
        assert model.best_iteration >= 0
        assert "validation_0" in model.evals_result()


@pytest.mark.parametrize("variant", ["original", "proposed"])
def test_empty_screen_retains_baseline(variant):
    X = np.arange(10).reshape(-1, 1)
    result = fit_crda(
        X, np.ones(len(X)), variant=variant, xgb_params={"n_estimators": 1}
    )
    assert result.features == ()
    assert result.model is result.augmented is result.baseline


def test_unseen_category_becomes_missing():
    X = pd.DataFrame({"group": pd.Categorical(["a", "b", "a", "new"])})
    result = fit_crda(X.iloc[:3], [1, 2, 1], variant="proposed")
    data = result.prediction_data(X.iloc[3:])
    assert list(data.group.cat.categories) == ["a", "b"]
    assert data.group.isna().all()
    assert np.isfinite(result.model.predict(data)).all()


@pytest.mark.parametrize("student_error,accepted", [(0, True), (2, False), (1, False)])
def test_gate_selects_model_from_paired_errors(monkeypatch, student_error, accepted):
    # Six wins give a one-sided signed-rank p-value of 1/64. Ties and losses retain baseline.
    class Constant:
        def __init__(self, value):
            self.value = value

        def predict(self, X):
            return np.full(len(X), self.value)

    def constant_pair(*args):
        return crda.FitResult(Constant(1), Constant(student_error), (), {})

    monkeypatch.setattr(crda, "_fit_pair", constant_pair)
    X = np.arange(12).reshape(-1, 1)
    result = fit_crda(X, np.zeros(12), variant="original", gate_folds=6)
    assert (result.model is result.augmented) == accepted


@pytest.mark.parametrize("features,ratio", [([], 1.25), (["x"], 0)])
def test_no_synthetic_rows(features, ratio):
    X = pd.DataFrame({"x": [1, 2, 3]})
    y = X.x.to_numpy()
    combined, targets, weights = crda.augment_regression(
        X, y, y, None, features, "original", Augmentation(ratio=ratio), 0
    )
    pd.testing.assert_frame_equal(combined, X)
    np.testing.assert_array_equal(targets, y)
    np.testing.assert_array_equal(weights, np.ones(3))
