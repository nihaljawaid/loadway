# Model Card — LOADWAY Fair-Fare Estimator (`Ridge+ W3`)

Following *Model Cards for Model Reporting* (Mitchell et al., 2019).

## Model Details
- **Developer:** Nihal Raza (F23608053), BS Software Engineering, NUTECH
- **Instructor:** Syeda Hafsa Ali (Data Science Theory — DS-CCP-FINAL)
- **Model Family:** Regularised linear regression (`Ridge`) on `log(fare)` via `TransformedTargetRegressor` with `StandardScaler` + `OneHotEncoder` inside a scikit-learn `Pipeline`
- **Version:** v3.0 (Week 3 Final CCP, `SEED = 42`)
- **Features:** `distance_km`, `log1p(distance_km)`, `inv_distance (1/d)`, `is_short_100km`, `weight_kg` (per-vehicle train-median imputed), `log1p(weight_kg)`, `weight_missing` flag, `days_since_start`, `vehicle_type` (one-hot), and vehicle-specific `distance`, `weight`, and `inv_distance` interactions.
- **Excluded features (deliberate):** `trip_id` (identifier), `cargo_type` (no gain), `hour`/`weekday`/`month` (no gain), `origin`/`destination` (no gain + privacy reduction).
- **Training Split:** 2,362 synthetic bookings (`2024-01-01` to `2025-06-30`). Validation (`2025-07-01` to `2025-09-30`, n = 371) used for feature/model selection; Test (`2025-10-01` to `2025-11-30`, n = 267) evaluated once.

## Intended Use
- **Primary use:** Pre-acceptance fare reference estimate (and ±15% fairness band) for customers and drivers on a digital goods transportation marketplace, accompanied by human-readable factor multipliers.
- **Out-of-scope uses:** Automated binding pricing without human/market override, dynamic surge pricing, payment settlement, or deployment on **real** Pakistani freight bookings without retraining on real, consented data.

## Factors & Fairness Considerations
- Evaluated across `vehicle_type` (6 classes), `distance_band` (4 bands), `weight_band` (3 bands), and `weight_missing` flag with 95% bootstrap confidence intervals.
- Subgroups with `n < 50` on the held-out test split (e.g., Trailers, trips >600 km, missing weights) have wider uncertainty and are explicitly flagged.

## Caveats & Limitations
- **Synthetic data only:** All metrics measure performance on a simulated dataset (`src/generate_loadway_data.py`, ~7% Gaussian multiplicative noise → ~5.6% theoretical MAPE floor). They do **not** establish real-world accuracy.
- **Drift & retraining:** A linear time trend extrapolates the simulated fuel-price drift; in real operations, non-linear fuel shocks require monthly rolling retraining or an explicit fuel-price index.
- **Gaming risk:** Because weight drives predicted fare, customers could under-declare weight to lower quotes; operational deployment requires weight-range validation and post-pickup adjustment rules.
- **Unseen categories:** Unknown vehicle classes silently map to zero one-hot vectors unless intercepted by `src/explain.py:validate_booking_input`.

## Ethical & Environmental Notes
- **Privacy:** Contains zero real personal data; excludes origin/destination city labels from modelling.
- **Compute footprint:** Analytical estimate under 0.01 g CO₂e per retrain on a standard laptop CPU (see `reports/results/final_compute_cost.json`).

## References
- Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAT\* 2019*. arXiv:1810.03993.
