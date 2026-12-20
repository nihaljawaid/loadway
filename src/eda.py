"""Assignment 3 EDA: data-quality audit, summary statistics and Figures 1-4."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from . import config as C, data_prep as D

def main():
    sns.set_theme(style="whitegrid"); C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = D.load_raw(); num = df[["fare", "distance_km", "weight_kg"]]
    print(df.shape, df.date.min(), df.date.max()); print(df.isna().sum())
    print("exact duplicates:", df.duplicated().sum(), "| repeated trip_id:", df.trip_id.duplicated().sum())
    print(num.describe().round(1)); print("skew:", num.skew().round(2).to_dict())
    for c in num:
        q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
        print(c, "IQR outliers:", int(((df[c] < q1 - 1.5 * i) | (df[c] > q3 + 1.5 * i)).sum()))
    print(df.vehicle_type.value_counts()); print(df.cargo_type.value_counts())
    print(num.corr().round(3))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df.fare, bins=50, ax=ax[0]); ax[0].set_title("Fare (PKR), raw")
    sns.histplot(np.log1p(df.fare), bins=50, ax=ax[1], color="C1"); ax[1].set_title("log(1 + fare)")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "fig1.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4.5)); sns.scatterplot(data=df, x="distance_km", y="fare", hue="vehicle_type", s=12, alpha=.6)
    plt.title("Fare vs distance"); plt.tight_layout(); plt.savefig(C.FIG_DIR / "fig2.png", dpi=150); plt.close()
    order = df.groupby("vehicle_type").fare.median().sort_values().index
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=df, x="vehicle_type", y="fare", order=order, ax=ax[0]); ax[0].tick_params(axis="x", rotation=35)
    sns.boxplot(data=df, x="cargo_type", y="fare", ax=ax[1]); ax[1].tick_params(axis="x", rotation=35)
    ax[0].set_title("Fare by vehicle type"); ax[1].set_title("Fare by cargo type")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "fig3.png", dpi=150); plt.close()
    plt.figure(figsize=(5, 4)); sns.heatmap(num.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
    plt.title("Correlation heatmap"); plt.tight_layout(); plt.savefig(C.FIG_DIR / "fig4.png", dpi=150); plt.close()

if __name__ == "__main__":
    main()
