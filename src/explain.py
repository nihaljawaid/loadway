"""Explainability & safety helpers for the log-linear Ridge/Ridge+ fare model.

For a linear model on log(fare), each feature's exact contribution in log-space is
beta_j * z_j (which equals its exact Shapley value under an independent baseline).
Exponentiating gives multiplicative factors that customers and drivers can read directly.
"""
import numpy as np
import pandas as pd


def get_feature_names(ttr_model):
    pipe = ttr_model.regressor_
    prep = pipe.named_steps["prep"]
    names = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            names.extend(list(trans.get_feature_names_out(cols)))
    return names


def extract_ridge_coefficients(ttr_model):
    pipe = ttr_model.regressor_
    reg = pipe.named_steps["reg"]
    names = get_feature_names(ttr_model)
    coefs = reg.coef_
    df = pd.DataFrame({
        "feature": names,
        "coef_log_std": coefs,
        "abs_coef": np.abs(coefs),
        "mult_per_1sd": np.exp(coefs),
        "pct_effect_per_1sd": (np.exp(coefs) - 1.0) * 100.0,
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)
    return df, float(reg.intercept_)


def explain_single_booking(ttr_model, row_df):
    """Return predicted fare and human-readable factor breakdown for one booking row."""
    pipe = ttr_model.regressor_
    fb = pipe.named_steps["features"]
    prep = pipe.named_steps["prep"]
    reg = pipe.named_steps["reg"]

    built = fb.transform(row_df)
    Z = prep.transform(built)
    names = get_feature_names(ttr_model)
    contribs = Z[0] * reg.coef_
    log_pred = float(reg.intercept_ + contribs.sum())
    pred_fare = float(np.exp(log_pred))
    base_fare = float(np.exp(reg.intercept_))

    grouped = {
        "Distance & route scale": 0.0,
        "Short-trip minimum charge": 0.0,
        "Load weight": 0.0,
        "Vehicle class & slope": 0.0,
        "Fuel / time trend": 0.0,
    }
    for n, c in zip(names, contribs):
        if n.startswith("inv_dist") or n == "is_short_100km":
            grouped["Short-trip minimum charge"] += float(c)
        elif n.startswith("vehicle_type_") or n.startswith("dist_x_") or n.startswith("wt_x_"):
            grouped["Vehicle class & slope"] += float(c)
        elif "weight" in n:
            grouped["Load weight"] += float(c)
        elif "distance" in n:
            grouped["Distance & route scale"] += float(c)
        elif "days_since_start" in n:
            grouped["Fuel / time trend"] += float(c)

    breakdown = []
    for k, v in grouped.items():
        breakdown.append({
            "factor": k,
            "log_contrib": round(v, 4),
            "multiplier": round(float(np.exp(v)), 3),
            "pct_vs_typical": round((float(np.exp(v)) - 1.0) * 100.0, 1),
        })
    return {
        "base_typical_fare_pkr": round(base_fare, 0),
        "predicted_fare_pkr": round(pred_fare, 0),
        "breakdown": breakdown,
    }


def validate_booking_input(distance_km, weight_kg, vehicle_type, known_vehicles):
    """Lightweight deployment guardrail against adversarial or out-of-range inputs."""
    warnings = []
    if distance_km <= 0 or distance_km > 2000:
        warnings.append(f"Distance ({distance_km} km) is outside supported range (8-1,500 km).")
    elif distance_km < 8 or distance_km > 1500:
        warnings.append(f"Distance ({distance_km} km) extrapolates beyond training range (8-1,500 km).")
    if weight_kg is not None and not np.isnan(weight_kg):
        if weight_kg <= 0:
            warnings.append(f"Weight ({weight_kg} kg) must be positive; will trigger imputation/review.")
        elif weight_kg > 35000:
            warnings.append(f"Weight ({weight_kg} kg) exceeds heavy-trailer training max (29,975 kg).")
    if vehicle_type not in known_vehicles:
        warnings.append(f"Unseen vehicle class '{vehicle_type}' -> falls back to global encoding; flag for manual quote.")
    return warnings
