# CRDA for XGBoost regression

Fit an XGBoost teacher on real training rows. For an anchor with response `y` and teacher predictions `p` at the anchor and `q` at its perturbed copy, train a fresh XGBoost student on the original rows plus synthetic rows labeled `y + (q - p)`.

| Variant | Feature screening | Perturbation | Default model selection |
| --- | --- | --- | --- |
| `original` | Exclude PC neighbors of the residual. Keep features with absolute Pearson correlation below 0.1 **and** p-value above 0.05. Rank by absolute target correlation minus absolute residual correlation. | Tile the training rows in order and truncate. Multiply the same top-ranked, mean-centered features by one shared random factor per synthetic row. | One-sided Wilcoxon signed-rank test on paired MSE differences across 10 real validation folds (at most the number of training rows). Select the student when p < 0.05. |
| `proposed` | Exclude PC neighbors and features with absolute residual correlation at least 0.1 **and** p-value at most 0.05. | Sample anchors uniformly with replacement. Draw a subset size uniformly from one to the number of available features, capped at `max_features`. Sample those features without replacement and perturb them independently. | Use the student when the screen retains a feature. |

Both use PC with Fisher-Z at 0.05 on numerical features, residual and target. The original generator follows the [paper implementation](https://github.com/mhmohebbi/CRDA/blob/811e82e/src/experiment.py). The proposed variant follows the `CRDA-variant.md` proposal in the XGBoost research checkout. Both use the proposal's fixed starting configuration for comparison: 1.25 synthetic rows per training row (rounded down in total), up to two features per row, uniform noise in [-0.7, 0.7], and unit row weights. Both models train on responses in their original units. The authors’ reproduction pipeline scales the response to [0, 1] and tunes model and augmentation parameters.

## Run

From the dxgb_bench project root:

```sh
python -m pip install -r experiments/crda/requirements.txt
python -m experiments.crda data.csv --target response --folds 5
```

The command writes one CSV record per outer fold and variant, including baseline, raw augmented and selected MSE on the same real test rows. Each inner gate fold refits the teacher, screening and augmentation using only its training partition. Set `--gate-folds 0` for a faster comparison of the generators alone. Use `--validation-fraction 0.15` to reserve real training rows for early stopping within each fit. The default uses fixed boosting rounds.

```python
from experiments.crda import Augmentation, fit_crda

result = fit_crda(
    X_train,
    y_train,
    variant="original",
    augmentation=Augmentation(max_features=2),
    xgb_params={"n_estimators": 300, "max_depth": 3},
    validation_fraction=0.15,
    seed=42,
)
predictions = result.model.predict(result.prediction_data(X_test))
```

The API accepts dense numerical matrices and pandas DataFrames with numeric and categorical columns. Use pandas string or `category` columns for categorical features. Each fit learns its category vocabulary from its real training rows. `result.prediction_data(X_test)` maps previously unseen categories to missing for inference. The teacher and student see all columns. The screen uses complete cases across nonconstant numerical columns and ignores categorical columns. Synthetic rows keep anchor categories and missing values. The proposed generator samples observed eligible coordinates on each row. A constant target or residual, insufficient complete cases, a singular Fisher-Z screen, or an empty eligible set returns the baseline. The selected estimator can be saved with its usual XGBoost `save_model` method.

Run the tuned suite on cached public regression datasets with `python experiments/crda/tuned_suite.py --offline`. Use `--list` to see the available datasets.
