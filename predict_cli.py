"""Lightweight CLI demo for LOADWAY fare prediction (no Streamlit required).

Usage:
    python predict_cli.py --vehicle "6-Wheeler Truck" --distance 300 --weight 6000 --date 2025-11-15
"""
import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from src import explain as EX

MODEL_PATH = Path(__file__).resolve().parent / "models" / "loadway_final_model.joblib"


def main():
    p = argparse.ArgumentParser(description="LOADWAY fair-fare estimator with explanation")
    p.add_argument("--vehicle", default="6-Wheeler Truck")
    p.add_argument("--distance", type=float, default=300.0, help="Distance in km")
    p.add_argument("--weight", type=float, default=6000.0, help="Cargo weight in kg (omit or -1 for missing)")
    p.add_argument("--date", default="2025-11-15", help="Booking date YYYY-MM-DD")
    args = p.parse_args()

    art = joblib.load(MODEL_PATH)
    wt = np.nan if args.weight < 0 else args.weight
    row = pd.DataFrame([{
        "trip_id": "DEMO01", "date": pd.to_datetime(args.date),
        "origin": "N/A", "destination": "N/A",
        "vehicle_type": args.vehicle, "cargo_type": "General Goods",
        "distance_km": args.distance, "weight_kg": wt,
    }])

    warns = EX.validate_booking_input(args.distance, wt, args.vehicle, art["known_vehicles"])
    res = EX.explain_single_booking(art["model"], row)

    print("=" * 60)
    print(f"LOADWAY Fare Estimate  |  Model: {art['model_name']}")
    print(f"Held-out test MAPE: {art['test_mape_pct']:.2f}%  |  RMSE: PKR {art['test_rmse_pkr']:,.0f}")
    print("=" * 60)
    print(f"Vehicle : {args.vehicle}")
    print(f"Distance: {args.distance:.1f} km | Weight: {'missing (imputed)' if np.isnan(wt) else f'{wt:,.0f} kg'} | Date: {args.date}")
    print(f"\n  Suggested fair fare : PKR {res['predicted_fare_pkr']:,.0f}")
    print(f"  ±15% fairness band  : PKR {res['predicted_fare_pkr']*0.85:,.0f} – PKR {res['predicted_fare_pkr']*1.15:,.0f}")
    print(f"  (Baseline typical booking: PKR {res['base_typical_fare_pkr']:,.0f})\n")
    print("Factor breakdown:")
    for b in res["breakdown"]:
        print(f"  - {b['factor']:<28} {b['multiplier']:>5.2f}x  ({b['pct_vs_typical']:+6.1f}%)")
    if warns:
        print("\nGuardrail warnings:")
        for w in warns:
            print(f"  [!] {w}")
    print("\nNote: Trained on synthetic data — for demonstration only.")


if __name__ == "__main__":
    main()
