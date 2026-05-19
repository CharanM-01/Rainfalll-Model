"""
train_pipeline.py
=================
Standalone training script — run without Streamlit.
Trains all 5 models, prints evaluation metrics, saves best model as pickle.

Usage:
    python train_pipeline.py
    python train_pipeline.py --csv "Port Blair.csv" --out rainfall_model.pkl
"""

import argparse, warnings, os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ─── Constants ──────────────────────────────────────────────────────────────
FEATURES = [
    "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "T2M", "T2M_MIN", "T2M_MAX",
    "QV2M", "RH2M", "WS2M", "GWETTOP", "YEAR", "Month", "Day"
]
TARGET     = "PRECTOTCORR"
TRAIN_YRS  = (1995, 2016)
TEST_YRS   = (2017, 2020)
UNSEEN_YRS = (2021, 2025)


# ─── Data loading ────────────────────────────────────────────────────────────
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skiprows=20)
    from scipy import stats

    # Step 1: Replace sentinel missing values
    df.replace(-999, np.nan, inplace=True)
    df.dropna(inplace=True)

    # Step 2: Multi-column noise removal (IQR ∩ Z-score per feature)
    noise_cols = [
        "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN",
        "T2M", "T2M_MAX", "T2M_MIN",
        "PRECTOTCORR", "RH2M", "QV2M", "WS2M"
    ]
    noisy_rows = pd.Series(False, index=df.index)
    for col in noise_cols:
        Q1  = df[col].quantile(0.25)
        Q3  = df[col].quantile(0.75)
        IQR = Q3 - Q1
        iqr_mask = (df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)
        z_scores = np.abs(stats.zscore(df[col]))
        z_mask   = z_scores > 3
        noisy_rows = noisy_rows | (iqr_mask & z_mask)
    df = df[~noisy_rows].reset_index(drop=True)
    df["_date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-" + df["DOY"].astype(str), format="%Y-%j"
    )
    df["Month"] = df["_date"].dt.month
    df["Day"]   = df["_date"].dt.day
    df.drop(columns=["_date", "DOY"], inplace=True)
    return df


# ─── Model definitions ───────────────────────────────────────────────────────
def build_models() -> dict:
    return {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestRegressor(
                n_estimators=200, max_depth=12,
                min_samples_split=5, random_state=42, n_jobs=-1))
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  XGBRegressor(
                n_estimators=300, max_depth=7, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=0))
        ]),
        "SVR": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  SVR(kernel="rbf", C=100, epsilon=0.1, gamma="scale"))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  GradientBoostingRegressor(
                n_estimators=200, max_depth=5, learning_rate=0.08,
                subsample=0.8, random_state=42))
        ]),
        "ANN (MLP)": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  MLPRegressor(
                hidden_layer_sizes=(128, 64, 32), activation="relu",
                max_iter=500, learning_rate_init=0.001,
                random_state=42, early_stopping=True,
                validation_fraction=0.1))
        ]),
    }


# ─── Metrics helper ──────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R²":   round(r2_score(y_true, y_pred), 4),
        "RMSE": round(np.sqrt(mse), 4),
        "MAE":  round(mean_absolute_error(y_true, y_pred), 4),
        "MSE":  round(mse, 4),
    }


# ─── Training pipeline ───────────────────────────────────────────────────────
def train_and_evaluate(df: pd.DataFrame) -> tuple:
    unseen_df  = df[df["YEAR"] >= 2021]

    pool_years = sorted(df[df["YEAR"] <= 2020]["YEAR"].unique())
    rng        = np.random.default_rng(seed=42)
    rng.shuffle(pool_years)

    n_train     = int(len(pool_years) * 0.80)
    train_years = set(pool_years[:n_train])
    test_years  = set(pool_years[n_train:])

    train_df = df[df["YEAR"].isin(train_years)]
    test_df  = df[df["YEAR"].isin(test_years)]

    X_train, y_train = train_df[FEATURES].values,  train_df[TARGET].values
    X_test,  y_test  = test_df[FEATURES].values,   test_df[TARGET].values
    X_uns,   y_uns   = unseen_df[FEATURES].values, unseen_df[TARGET].values

    models  = build_models()
    results = {}

    for name, pipe in models.items():
        print(f"  Training {name}…", end=" ", flush=True)
        pipe.fit(pd.DataFrame(X_train, columns=FEATURES), y_train)
        print("done.")

        results[name] = {
            "pipe": pipe,
            "train_metrics": compute_metrics(y_train, pipe.predict(
                pd.DataFrame(X_train, columns=FEATURES))),
            "test_metrics":  compute_metrics(y_test,  pipe.predict(
                pd.DataFrame(X_test,  columns=FEATURES))),
            "y_test":        y_test,
            "y_test_pred":   pipe.predict(pd.DataFrame(X_test, columns=FEATURES)),
            "y_unseen":      y_uns,
            "y_unseen_pred": pipe.predict(pd.DataFrame(X_uns, columns=FEATURES)),
        }

    ranked = sorted(results.items(),
                    key=lambda x: (x[1]["test_metrics"]["R²"],
                                   -x[1]["test_metrics"]["RMSE"]),
                    reverse=True)
    best_name = ranked[0][0]
    return results, ranked, best_name


# ─── Print results table ─────────────────────────────────────────────────────
def print_metrics_table(results: dict, ranked: list, best_name: str):
    sep = "-" * 90
    print("\n" + sep)
    print(f"{'Rank':<5}{'Model':<22}{'Train R²':<12}{'Test R²':<12}"
          f"{'Test RMSE':<12}{'Test MAE':<12}{'Test MSE':<14}{'Selected'}")
    print(sep)
    for i, (name, res) in enumerate(ranked):
        te = res["test_metrics"]
        tr = res["train_metrics"]
        tag = "<-- BEST" if name == best_name else ""
        print(f"{i+1:<5}{name:<22}{tr['R²']:<12}{te['R²']:<12}"
              f"{te['RMSE']:<12}{te['MAE']:<12}{te['MSE']:<14}{tag}")
    print(sep)
    print(f"\n✅ Best model: {best_name}")
    best_te = results[best_name]["test_metrics"]
    print(f"   Test R²={best_te['R²']}  RMSE={best_te['RMSE']}  "
          f"MAE={best_te['MAE']}  MSE={best_te['MSE']}")


# ─── Save plots ──────────────────────────────────────────────────────────────
def save_plots(results: dict, best_name: str, df: pd.DataFrame, out_dir: str = "."):
    res = results[best_name]
    os.makedirs(out_dir, exist_ok=True)

    # 1. Actual vs Predicted — test
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(res["y_test"],      label="Actual",    alpha=0.8, lw=0.9, color="#1a73e8")
    ax.plot(res["y_test_pred"], label="Predicted", alpha=0.8, lw=0.9, color="#e53935")
    ax.set_title(f"Actual vs Predicted (Test 2017–2020) — {best_name}", fontweight="bold")
    ax.set_xlabel("Day index"); ax.set_ylabel("Rainfall mm/day"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out_dir}/plot_actual_vs_predicted.png", dpi=130)
    plt.close(fig)

    # 2. Residuals
    residuals = res["y_test"] - res["y_test_pred"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(res["y_test_pred"], residuals, alpha=0.3, s=7, color="#555")
    axes[0].axhline(0, color="red", ls="--")
    axes[0].set_title("Residuals vs Fitted"); axes[0].set_xlabel("Fitted"); axes[0].set_ylabel("Residual")
    axes[1].hist(residuals, bins=60, color="#1a73e8", edgecolor="white")
    axes[1].axvline(0, color="red", ls="--"); axes[1].set_title("Residual Distribution")
    fig.tight_layout(); fig.savefig(f"{out_dir}/plot_residuals.png", dpi=130)
    plt.close(fig)

    # 3. Feature importance (best model if tree-based)
    if best_name in ("Random Forest", "XGBoost", "Gradient Boosting"):
        imp = res["pipe"].named_steps["model"].feature_importances_
        fi_df = pd.DataFrame({"Feature": FEATURES, "Importance": imp}).sort_values("Importance")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(fi_df["Feature"], fi_df["Importance"], color="#1a73e8")
        ax.set_title(f"Feature Importance — {best_name}", fontweight="bold")
        fig.tight_layout(); fig.savefig(f"{out_dir}/plot_feature_importance.png", dpi=130)
        plt.close(fig)

    # 4. Model comparison bar chart
    names = list(results.keys())
    te_r2   = [results[n]["test_metrics"]["R²"]   for n in names]
    te_rmse = [results[n]["test_metrics"]["RMSE"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(names, te_r2, color="#1a73e8", edgecolor="white")
    axes[0].set_title("Test R² — All Models"); axes[0].set_ylabel("R²")
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[1].bar(names, te_rmse, color="#e53935", edgecolor="white")
    axes[1].set_title("Test RMSE — All Models"); axes[1].set_ylabel("RMSE")
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(f"{out_dir}/plot_model_comparison.png", dpi=130)
    plt.close(fig)

    # 5. Time-series
    annual = df.groupby("YEAR")[TARGET].mean()
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(annual.index, annual.values, marker="o", ms=4, color="#1a73e8")
    ax.axvspan(TRAIN_YRS[0],  TRAIN_YRS[1],  alpha=0.08, color="blue",   label="Train")
    ax.axvspan(TEST_YRS[0],   TEST_YRS[1],   alpha=0.10, color="orange", label="Test")
    ax.axvspan(UNSEEN_YRS[0], UNSEEN_YRS[1], alpha=0.10, color="green",  label="Unseen")
    ax.set_title("Annual Mean Rainfall — Port Blair"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out_dir}/plot_timeseries.png", dpi=130)
    plt.close(fig)

    # 6. Unseen predictions
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(res["y_unseen"],      label="Actual",    alpha=0.7, lw=0.8, color="#1a73e8")
    ax.plot(res["y_unseen_pred"], label="Predicted", alpha=0.7, lw=0.8, color="#e53935")
    ax.set_title(f"Unseen Years (2021–2025) — {best_name}"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out_dir}/plot_unseen.png", dpi=130)
    plt.close(fig)

    print(f"\n📊 Plots saved to '{out_dir}/'")


# ─── Entry point ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train rainfall prediction models")
    parser.add_argument("--csv", default="Port Blair.csv", help="Path to CSV dataset")
    parser.add_argument("--out", default="rainfall_model.pkl", help="Output pickle path")
    parser.add_argument("--plots", default="plots", help="Directory to save plots")
    args = parser.parse_args()

    print(f"📂 Loading dataset: {args.csv}")
    df = load_data(args.csv)
    print(f"   Loaded {len(df):,} records ({df['YEAR'].min()}–{df['YEAR'].max()})")

    print("\n🏋️ Training models…")
    results, ranked, best_name = train_and_evaluate(df)

    print_metrics_table(results, ranked, best_name)

    print(f"\n💾 Saving best model ({best_name}) → {args.out}")
    joblib.dump(results[best_name]["pipe"], args.out)
    print(f"   Saved. File size: {os.path.getsize(args.out)/1024:.1f} KB")

    save_plots(results, best_name, df, args.plots)

    print("\n✅ Pipeline complete.")


if __name__ == "__main__":
    main()
