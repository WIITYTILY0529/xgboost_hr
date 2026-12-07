# Ballpark Home Run Effect

This project tests whether the effect of exit velocity and launch angle on home run probability depends on the ballpark and on the direction of the batted ball (left, center, right). Two model families answer the same question: XGBoost with permutation importance and SHAP, and a spline logistic regression with park × direction interactions.

**Key result:** in the spline logistic model, home run probability is most sensitive to launch angle in San Diego to right field, Boston to left, and Cleveland to right. Peak sensitivity is about +0.34 to +0.39 home run probability per degree in the most sensitive region of the EV × LA grid. The ranking of 90 park–direction combinations is in [`data/processed/park_sensitivity_ranking.csv`](data/processed/park_sensitivity_ranking.csv).

## Research question

Wall height and fence distance differ by park and by field. Given the same exit velocity, does a small change in launch angle matter more in some park–direction combinations than others, for example to left field at Fenway Park?

## Data

| Input | Description | Location |
| --- | --- | --- |
| Preprocessed batted balls | Statcast batted balls with park, hit coordinates, exit velocity, launch angle, and outcome. Input to both models. | `data/raw/pa_preprocessed_2.csv` (**missing**) |
| Threshold-experiment input | Input to `scripts/analysis/threshold_sweep*.py` | `data/raw/pa_preprocessed.csv` (**missing**) |
| Distribution input | Input to `scripts/analysis/ev_angle_distribution.py` | `data/raw/pa_data.csv` (**missing**) |
| Savant export | A stored Statcast export; not confirmed to be the same data as the files above | `data/raw/savant_data-7.csv` |

The seasons used are not recorded; the shared filter excludes 2020–2021. Statcast data comes from Baseball Savant; follow MLB's terms of use.

## Method

**Shared preprocessing** (`src/park_hr_effect/data.py`):

- Drop the 2020 and 2021 seasons, ground balls, popups, and inside-the-park home runs.
- Calculate the spray angle from hit coordinates, and bucket it into left (−45° to −15°), center (−15° to 15°), and right (15° to 45°).
- Target: `is_homerun`.

**Spline logistic** (`scripts/spline_logistic/`):

- Keep launch angles from 0° to 50°, and park–direction groups with at least 300 batted balls.
- Cubic B-spline bases (4 quantile knots) for launch angle and exit velocity, with park–direction dummies and their interactions with both bases.
- Sensitivity = change in predicted home run probability per degree of launch angle (a finite difference with a +0.5° step), on a 40 × 40 angle × velocity grid for each park–direction. Ranked by mean and peak sensitivity.

**XGBoost** (`scripts/xgboost/run_analysis.py`):

- 75/25 stratified train–test split (`random_state=42`); 500 trees, learning rate 0.03, depth 4, `scale_pos_weight` for class imbalance.
- Per-park models for each park–direction group with at least 300 batted balls: 400 trees, learning rate 0.05, depth 4.
- Test AUC, precision, recall, and F1; permutation importance and SHAP values for launch angle and exit velocity by park.

## Results

| File | Content |
| --- | --- |
| `data/processed/park_sensitivity_ranking.csv` | Mean, peak, 10th and 90th percentile sensitivity, and share positive, per park–direction |
| `data/processed/park_angle_sensitivity_stats.csv` | Mean sensitivity per park–direction |
| `data/processed/sensitivity_surfaces.csv` | Full sensitivity grids |
| `outputs/figures/spline_logistic/` | Sensitivity maps and ranking |
| `outputs/figures/xgboost/` | Predictions, SHAP vs. permutation importance, top-5 parks |
| `outputs/figures/comparison/` | Two-park probability surfaces (for example BOS vs. TB to left) |
| `outputs/models/spline_logistic/` | Fitted spline logistic models (`.pkl`) |

XGBoost test metrics are printed to the console and not saved.

## Reproduce

Requires Python 3.12 and `data/raw/pa_preprocessed_2.csv`, which is not in the repository.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\spline_logistic\train_model.py
.\.venv\Scripts\python.exe scripts\spline_logistic\run_sensitivity_ranking.py
.\.venv\Scripts\python.exe scripts\spline_logistic\compare_parks.py
.\.venv\Scripts\python.exe scripts\spline_logistic\compare_sensitivity.py
.\.venv\Scripts\python.exe scripts\xgboost\run_analysis.py
.\.venv\Scripts\python.exe -m pytest
```

`train_model.py` writes the models to `outputs/models/spline_logistic/`. The other scripts write tables to `data/processed/` and figures to `outputs/figures/`. Run times were not recorded; SHAP is the slowest step. Use `requirements-windows.lock.txt`, not the older `requirements.txt`, which lacks the ML packages.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/park_hr_effect/` | Shared batted-ball preprocessing |
| `scripts/spline_logistic/` | Spline logistic model, sensitivity, park comparisons |
| `scripts/xgboost/` | XGBoost, permutation importance, SHAP |
| `scripts/analysis/` | Threshold sweeps and EV × LA distributions |
| `experiments/legacy_xgboost/`, `experiments/scratch/` | Early and diagnostic code |
| `data/raw/`, `data/processed/` | Inputs and generated tables |
| `outputs/figures/`, `outputs/models/` | Figures and fitted models |
| `tests/` | Preprocessing tests |

## Code map

What each code file does. Update this table when you add, rename, or remove a script.

| File | Role |
| --- | --- |
| `src/park_hr_effect/data.py` | `prepare_batted_balls()`: preparation shared by both model families |
| `scripts/spline_logistic/train_model.py` | Spline-logistic park model (scikit-learn `SplineTransformer`); saves models to `outputs/models/spline_logistic/` |
| `scripts/spline_logistic/run_sensitivity_ranking.py` | Launch-angle sensitivity (∂P/∂θ) by park for EV 95–105 mph and LA 18–40°, with a mean ranking |
| `scripts/spline_logistic/compare_parks.py` | Six-panel comparison of two parks: probabilities, their difference, and a sensitivity advantage map |
| `scripts/spline_logistic/compare_sensitivity.py` | Bin-level map of which park has the highest angle sensitivity |
| `scripts/xgboost/run_analysis.py` | League-wide XGBoost home-run prediction |
| `scripts/analysis/ev_angle_distribution.py` | Launch speed and angle distributions; HR physics heatmaps by park and spray bucket |
| `scripts/analysis/threshold_sweep.py`, `scripts/analysis/threshold_sweep_conditional.py` | F1-optimal XGBoost threshold per spray bucket; the conditional version adds conditional permutation importance |
| `experiments/legacy_xgboost/`, `experiments/scratch/` | Earlier XGBoost runs (feature importance, SHAP, pull/push) and scratch models |

## Limitations

- The main input files are missing, so no result can currently be reproduced from the repository.
- The park effect is confounded with the batters and pitchers who play there most (the home team), and with weather.
- Spray direction is not adjusted for batter handedness.
- Sensitivity is a finite difference of model predictions and inherits the spline model's smoothing (only 4 knots).
- The XGBoost split is random, not by season, so the test set is not out-of-time.

## References

- Lundberg and Lee, "A unified approach to interpreting model predictions," *NeurIPS* 2017 (SHAP).
- Chen and Guestrin, "XGBoost: A scalable tree boosting system," *KDD* 2016.

## License

The code in this repository is released under the [MIT License](LICENSE). Statcast data remains subject to the terms of its original source.
