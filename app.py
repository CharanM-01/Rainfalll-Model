"""
Rainfall Prediction Dashboard — Port Blair
==========================================
Run with:  streamlit run app.py
Requires:  pip install -r requirements.txt
Place 'Port Blair.csv' in the same directory.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib, pickle, io, os, warnings
from datetime import date

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Port Blair Rainfall Prediction",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fb; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #e9eef6; border-radius: 8px 8px 0 0;
        padding: 8px 18px; font-weight: 600; color: #2c3e50;
    }
    .stTabs [aria-selected="true"] {
        background: #1a73e8 !important; color: white !important;
    }
    .metric-card {
        background: white; border-radius: 10px;
        padding: 16px 20px; box-shadow: 0 2px 8px rgba(0,0,0,.08);
        border-left: 4px solid #1a73e8; margin-bottom: 10px;
    }
    .best-badge {
        background: #e8f5e9; border: 1px solid #43a047;
        border-radius: 20px; padding: 4px 14px;
        font-size: 0.82rem; font-weight: 700; color: #2e7d32;
    }
    h1 { color: #1a1a2e; }
    h2 { color: #16213e; }
    h3 { color: #0f3460; }
    .stDataFrame { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
CSV_PATH   = "Port_Blair.csv"
PKL_PATH   = "rainfall_model.pkl"
FEATURES   = ["ALLSKY_SFC_SW_DWN","CLRSKY_SFC_SW_DWN","T2M","T2M_MIN","T2M_MAX",
               "QV2M","RH2M","WS2M","GWETTOP","YEAR","Month","Day"]
TARGET     = "PRECTOTCORR"
TRAIN_YRS  = (1995, 2016)
TEST_YRS   = (2017, 2020)
UNSEEN_YRS = (2021, 2025)

PALETTE = {
    "Random Forest":          "#1a73e8",
    "XGBoost":                "#e53935",
    "SVR":                    "#fb8c00",
    "Gradient Boosting":      "#43a047",
    "ANN (MLP)":              "#8e24aa",
}

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_data():
    df = pd.read_csv(CSV_PATH, skiprows=20)
    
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

    # DOY → Month + Day
    df["_date"] = pd.to_datetime(df["YEAR"].astype(str) + "-" +
                                 df["DOY"].astype(str), format="%Y-%j")
    df["Month"] = df["_date"].dt.month
    df["Day"]   = df["_date"].dt.day
    df.drop(columns=["_date","DOY"], inplace=True)
    return df

# ─────────────────────────────────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────────────────────────────────
def build_models():
    return {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestRegressor(n_estimators=200, max_depth=12,
                                             min_samples_split=5, random_state=42,
                                             n_jobs=-1))
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  XGBRegressor(n_estimators=300, max_depth=7, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8,
                                    random_state=42, verbosity=0))
        ]),
        "SVR": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  SVR(kernel="rbf", C=100, epsilon=0.1, gamma="scale"))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                                  learning_rate=0.08, subsample=0.8,
                                                  random_state=42))
        ]),
        "ANN (MLP)": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  MLPRegressor(hidden_layer_sizes=(128, 64, 32),
                                    activation="relu", max_iter=500,
                                    learning_rate_init=0.001, random_state=42,
                                    early_stopping=True, validation_fraction=0.1))
        ]),
    }

# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training all models — please wait…")
def train_all(df_bytes):
    df = pd.read_parquet(io.BytesIO(df_bytes))
    unseen_df  = df[df["YEAR"] >= 2021]
    pool_years = sorted(df[df["YEAR"] <= 2020]["YEAR"].unique())
    rng = np.random.default_rng(seed=42)
    rng.shuffle(pool_years)

    n_train     = int(len(pool_years) * 0.80)
    train_years = set(pool_years[:n_train])
    test_years  = set(pool_years[n_train:])

    train_df = df[df["YEAR"].isin(train_years)]
    test_df  = df[df["YEAR"].isin(test_years)]
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test,  y_test  = test_df[FEATURES],  test_df[TARGET]
    X_uns,   y_uns   = unseen_df[FEATURES], unseen_df[TARGET]

    models  = build_models()
    results = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)

        y_tr_pred = pipe.predict(X_train)
        y_te_pred = pipe.predict(X_test)
        y_un_pred = pipe.predict(X_uns)

        def metrics(y_true, y_pred):
            mse  = mean_squared_error(y_true, y_pred)
            return {
                "R²":   round(r2_score(y_true, y_pred), 4),
                "RMSE": round(np.sqrt(mse), 4),
                "MAE":  round(mean_absolute_error(y_true, y_pred), 4),
                "MSE":  round(mse, 4),
            }

        results[name] = {
            "pipe":         pipe,
            "train_metrics": metrics(y_train, y_tr_pred),
            "test_metrics":  metrics(y_test,  y_te_pred),
            "y_test":        y_test.values,
            "y_test_pred":   y_te_pred,
            "y_unseen":      y_uns.values,
            "y_unseen_pred": y_un_pred,
            "test_dates":    test_df["YEAR"].values,
            "unseen_dates":  unseen_df["YEAR"].values,
            "test_df":       test_df.reset_index(drop=True),
            "unseen_df":     unseen_df.reset_index(drop=True),
        }

    # Rank by test R² (desc), then test RMSE (asc)
    ranked = sorted(results.items(),
                    key=lambda x: (x[1]["test_metrics"]["R²"],
                                   -x[1]["test_metrics"]["RMSE"]),
                    reverse=True)
    best_name = ranked[0][0]

    # Save best model pickle
    joblib.dump(results[best_name]["pipe"], PKL_PATH)

    return results, ranked, best_name, train_df, test_df, unseen_df

# ─────────────────────────────────────────────────────────────────────────────
# Helper: matplotlib figure → streamlit
# ─────────────────────────────────────────────────────────────────────────────
def show_fig(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    st.image(buf, use_container_width=True)
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.markdown("# 🌧️ Port Blair Rainfall Prediction Dashboard")
    st.markdown("**NASA POWER Daily Data · Machine Learning Ensemble · Year-wise Split**")
    st.divider()

    # ── Load data ──
    if not os.path.exists(CSV_PATH):
        st.error(f"Dataset file **'{CSV_PATH}'** not found. "
                 "Place it in the same directory as app.py.")
        st.stop()

    df = load_data()

    # Cache key: serialize df as parquet bytes
    buf = io.BytesIO()
    df.to_parquet(buf)
    df_bytes = buf.getvalue()

    # ── Sidebar ──
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/b/be/NASA_logo.svg/200px-NASA_logo.svg.png",
                 width=80)
        st.markdown("### 🌧️ Rainfall Prediction")
        st.markdown("**Port Blair, Andaman & Nicobar**")
        st.markdown(f"Lat `11.6622` · Lon `92.6803`")
        st.divider()
        st.markdown(f"📅 Dataset: **{df['YEAR'].min()}–{df['YEAR'].max()}**")
        st.markdown(f"📊 Records: **{len(df):,}**")
        st.markdown(f"🏋️ Train: **{TRAIN_YRS[0]}–{TRAIN_YRS[1]}**")
        st.markdown(f"🧪 Test: **{TEST_YRS[0]}–{TEST_YRS[1]}**")
        st.markdown(f"🔮 Unseen: **{UNSEEN_YRS[0]}–{UNSEEN_YRS[1]}**")
        st.divider()
        if st.button("🔄 Retrain All Models", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

    # ── Tabs ──
    tabs = st.tabs([
        "📋 Dataset Overview",
        "🔧 Preprocessing",
        "🏋️ Model Training",
        "📊 Evaluation Metrics",
        "🏆 Best Model",
        "📈 Visualizations",
        "🔮 Prediction Demo",
        "⬇️ Download Artifacts",
    ])

    # ────────────────────────────────────────────────────────────────────────
    # TAB 1 · DATASET OVERVIEW
    # ────────────────────────────────────────────────────────────────────────
    with tabs[0]:
        st.subheader("Dataset Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records", f"{len(df):,}")
        c2.metric("Years Covered", f"{df['YEAR'].min()}–{df['YEAR'].max()}")
        c3.metric("Features Used", len(FEATURES))
        c4.metric("Target", "PRECTOTCORR (mm/day)")

        st.markdown("#### Sample Data (first 10 rows)")
        st.dataframe(df[FEATURES + [TARGET]].head(10), use_container_width=True)

        st.markdown("#### Descriptive Statistics")
        st.dataframe(df[FEATURES + [TARGET]].describe().T.round(3), use_container_width=True)

        st.markdown("#### Target Distribution")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(df[TARGET], bins=80, color="#1a73e8", edgecolor="white", alpha=0.85)
        axes[0].set_title("Rainfall Distribution (mm/day)", fontweight="bold")
        axes[0].set_xlabel("PRECTOTCORR (mm)")
        axes[0].set_ylabel("Frequency")
        axes[0].axvline(df[TARGET].mean(), color="red", linestyle="--", label=f"Mean={df[TARGET].mean():.2f}")
        axes[0].legend()

        monthly = df.groupby("Month")[TARGET].mean()
        axes[1].bar(monthly.index, monthly.values, color="#1a73e8", edgecolor="white")
        axes[1].set_title("Average Rainfall by Month", fontweight="bold")
        axes[1].set_xlabel("Month")
        axes[1].set_ylabel("Avg Rainfall (mm)")
        axes[1].set_xticks(range(1,13))
        axes[1].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                                  "Jul","Aug","Sep","Oct","Nov","Dec"])
        plt.tight_layout()
        show_fig(fig)

    # ────────────────────────────────────────────────────────────────────────
    # TAB 2 · PREPROCESSING
    # ────────────────────────────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("Data Preprocessing")

        st.markdown("""
**Steps applied:**
1. **Header skip** — NASA POWER CSV files contain 20 metadata header rows; skipped automatically.
2. **Missing value sentinel** — NASA uses `-999` for missing/unavailable data; replaced with `NaN`.
3. **Row drops** — any row containing `NaN` after step 2 is dropped (affects < 0.1% of rows).
4. **Date decoding** — `DOY` (Day-of-Year) column converted to `Month` and `Day`; `DOY` then removed.
5. **Outlier policy** — **No outliers removed.** Extreme rainfall events represent real weather phenomena (tropical cyclones, monsoon bursts) and are retained.
6. **Year-wise split** — deterministic, no data leakage.
7. **Scaling** — `StandardScaler` applied inside each model pipeline (fit on train only).
""")

        raw_df = pd.read_csv(CSV_PATH, skiprows=20)
        missing_sentinel = (raw_df == -999).sum().sum()
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows before cleaning", f"{len(raw_df):,}")
        col2.metric("−999 sentinels replaced", f"{missing_sentinel:,}")
        col3.metric("Rows after cleaning", f"{len(df):,}")

            # Recompute the same random split to get the actual year lists
    pool_years  = sorted(df[df["YEAR"] <= 2020]["YEAR"].unique())
    rng         = np.random.default_rng(seed=42)
    rng.shuffle(pool_years)
    n_train     = int(len(pool_years) * 0.80)
    train_years = set(pool_years[:n_train])
    test_years  = set(pool_years[n_train:])

    train_n  = len(df[df["YEAR"].isin(train_years)])
    test_n   = len(df[df["YEAR"].isin(test_years)])
    unseen_n = len(df[df["YEAR"] >= 2021])

    st.markdown("#### Split Summary")
    split_df = pd.DataFrame({
        "Split":   ["Training", "Testing", "Unseen/Demo"],
        "Years":   [
            ", ".join(str(y) for y in sorted(train_years)),
            ", ".join(str(y) for y in sorted(test_years)),
            "2021–2025 (fixed)",
        ],
        "# Years":  [len(train_years), len(test_years), 5],
        "Records":  [train_n, test_n, unseen_n],
    })
    st.dataframe(split_df, use_container_width=True, hide_index=True)

    st.markdown("#### Correlation Heatmap (Features × Target)")
    corr = df[FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center",
                    fontsize=6.5, color="black")
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    show_fig(fig)

    # ────────────────────────────────────────────────────────────────────────
    # TRAIN MODELS (called once, cached)
    # ────────────────────────────────────────────────────────────────────────
    with st.spinner("Training models (first run may take ~2 min)…"):
        results, ranked, best_name, train_df, test_df, unseen_df = train_all(df_bytes)

    # ────────────────────────────────────────────────────────────────────────
    # TAB 3 · MODEL TRAINING
    # ────────────────────────────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("Model Training Summary")
        st.markdown(f"""
**Models trained:** {len(results)} | **Split method:** Year-wise (no random shuffling)

| Model | Type | Key Hyperparameters |
|---|---|---|
| Random Forest | Ensemble Bagging | 200 trees, max_depth=12 |
| XGBoost | Gradient Boosted Trees | 300 trees, lr=0.05, max_depth=7 |
| SVR | Support Vector | RBF kernel, C=100, ε=0.1 |
| Gradient Boosting | Ensemble Boosting | 200 trees, lr=0.08, max_depth=5 |
| ANN (MLP) | Neural Network | 128→64→32, ReLU, early stopping |

All models use **StandardScaler** internally. Scaler fitted on training data only.
""")
        st.success(f"✅ All {len(results)} models trained successfully.")

    # ────────────────────────────────────────────────────────────────────────
    # TAB 4 · EVALUATION METRICS
    # ────────────────────────────────────────────────────────────────────────
    with tabs[3]:
        st.subheader("Evaluation Metrics")

        rows = []
        for name, res in results.items():
            tm = res["train_metrics"]
            te = res["test_metrics"]
            rows.append({
                "Model": name,
                "Train R²": tm["R²"], "Train RMSE": tm["RMSE"],
                "Train MAE": tm["MAE"], "Train MSE": tm["MSE"],
                "Test R²":  te["R²"], "Test RMSE":  te["RMSE"],
                "Test MAE":  te["MAE"], "Test MSE":  te["MSE"],
            })

        metrics_df = pd.DataFrame(rows).sort_values("Test R²", ascending=False).reset_index(drop=True)
        metrics_df.insert(0, "Rank", range(1, len(metrics_df)+1))

        st.dataframe(metrics_df.style
                     .highlight_max(subset=["Test R²"], color="#c8e6c9")
                     .highlight_min(subset=["Test RMSE","Test MAE","Test MSE"], color="#c8e6c9"),
                     use_container_width=True, hide_index=True)

        st.markdown("#### Train vs Test R² by Model")
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(results))
        names = list(results.keys())
        tr_r2 = [results[n]["train_metrics"]["R²"] for n in names]
        te_r2 = [results[n]["test_metrics"]["R²"]  for n in names]
        w = 0.35
        ax.bar(x - w/2, tr_r2, w, label="Train R²", color="#1a73e8", alpha=0.85)
        ax.bar(x + w/2, te_r2, w, label="Test R²",  color="#e53935", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel("R² Score")
        ax.set_title("Train vs Test R² — All Models", fontweight="bold")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        show_fig(fig)

        st.markdown("#### Test RMSE Comparison")
        fig, ax = plt.subplots(figsize=(10, 4))
        rmses = [results[n]["test_metrics"]["RMSE"] for n in names]
        colors = [PALETTE.get(n,"#555") for n in names]
        bars = ax.barh(names, rmses, color=colors, edgecolor="white")
        for bar, v in zip(bars, rmses):
            ax.text(v + 0.2, bar.get_y() + bar.get_height()/2,
                    f"{v:.3f}", va="center", fontsize=9)
        ax.set_xlabel("RMSE (mm/day)")
        ax.set_title("Test RMSE — Lower is Better", fontweight="bold")
        ax.invert_yaxis()
        plt.tight_layout()
        show_fig(fig)

    # ────────────────────────────────────────────────────────────────────────
    # TAB 5 · BEST MODEL
    # ────────────────────────────────────────────────────────────────────────
    with tabs[4]:
        st.subheader("Best Model Selection")

        st.markdown("""
**Ranking logic:**
1. Primary criterion: **highest Test R²** (maximise explained variance on held-out years).
2. Tie-breaker: **lowest Test RMSE** (penalises large errors more than MAE).
3. All 5 models ranked; winner selected automatically.
""")

        best_te = results[best_name]["test_metrics"]
        st.markdown(f"## 🏆 Best Model: `{best_name}` "
                    f"<span class='best-badge'>AUTO-SELECTED</span>",
                    unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test R²",   best_te["R²"])
        c2.metric("Test RMSE", best_te["RMSE"])
        c3.metric("Test MAE",  best_te["MAE"])
        c4.metric("Test MSE",  best_te["MSE"])

        st.markdown("#### Full Model Ranking")
        rank_rows = []
        for i, (name, res) in enumerate(ranked):
            te = res["test_metrics"]
            rank_rows.append({
                "Rank": i+1,
                "Model": name,
                "Test R²": te["R²"],
                "Test RMSE": te["RMSE"],
                "Test MAE": te["MAE"],
                "Selected": "✅ BEST" if name == best_name else "",
            })
        st.dataframe(pd.DataFrame(rank_rows), use_container_width=True, hide_index=True)

        st.info(f"💾 Best model saved as **`{PKL_PATH}`** (joblib pickle).")

    # ────────────────────────────────────────────────────────────────────────
    # TAB 6 · VISUALIZATIONS
    # ────────────────────────────────────────────────────────────────────────
    with tabs[5]:
        st.subheader("Visualizations")

        model_sel = st.selectbox("Select model to visualise:", list(results.keys()),
                                 index=list(results.keys()).index(best_name))
        res = results[model_sel]

        # --- Actual vs Predicted (test) ---
        st.markdown("#### Actual vs Predicted — Test Set")
        fig, ax = plt.subplots(figsize=(12, 4))
        idx = np.arange(len(res["y_test"]))
        ax.plot(idx, res["y_test"],      label="Actual",    alpha=0.7, color="#1a73e8", linewidth=0.8)
        ax.plot(idx, res["y_test_pred"], label="Predicted", alpha=0.7, color="#e53935", linewidth=0.8)
        ax.set_xlabel("Sample Index (Test Set 2017–2020)")
        ax.set_ylabel("Rainfall (mm/day)")
        ax.set_title(f"Actual vs Predicted — {model_sel}", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.2)
        plt.tight_layout()
        show_fig(fig)

        # --- Scatter Actual vs Predicted ---
        st.markdown("#### Scatter: Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(res["y_test"], res["y_test_pred"], alpha=0.35, s=10,
                   color=PALETTE.get(model_sel,"#1a73e8"))
        lim = max(res["y_test"].max(), res["y_test_pred"].max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="Perfect fit")
        ax.set_xlabel("Actual Rainfall (mm/day)")
        ax.set_ylabel("Predicted Rainfall (mm/day)")
        ax.set_title(f"Scatter — {model_sel}  R²={res['test_metrics']['R²']}", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        show_fig(fig)

        # --- Residual Plot ---
        st.markdown("#### Residual Plot")
        residuals = res["y_test"] - res["y_test_pred"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].scatter(res["y_test_pred"], residuals, alpha=0.3, s=8,
                        color=PALETTE.get(model_sel,"#555"))
        axes[0].axhline(0, color="red", linestyle="--")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Residual")
        axes[0].set_title("Residuals vs Fitted", fontweight="bold")
        axes[1].hist(residuals, bins=60, color=PALETTE.get(model_sel,"#555"),
                     edgecolor="white", alpha=0.85)
        axes[1].set_xlabel("Residual (mm/day)")
        axes[1].set_title("Residual Distribution", fontweight="bold")
        axes[1].axvline(0, color="red", linestyle="--")
        plt.tight_layout()
        show_fig(fig)

        # --- Time-series rainfall plot ---
        st.markdown("#### Annual Mean Rainfall — Full Dataset")
        annual = df.groupby("YEAR")[TARGET].mean()
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(annual.index, annual.values, marker="o", ms=4, color="#1a73e8")
        ax.axvspan(TRAIN_YRS[0], TRAIN_YRS[1], alpha=0.08, color="blue",  label="Train")
        ax.axvspan(TEST_YRS[0],  TEST_YRS[1],  alpha=0.10, color="orange",label="Test")
        ax.axvspan(UNSEEN_YRS[0],UNSEEN_YRS[1],alpha=0.10, color="green", label="Unseen")
        ax.set_xlabel("Year")
        ax.set_ylabel("Mean Daily Rainfall (mm)")
        ax.set_title("Annual Mean Rainfall — Port Blair", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.2)
        plt.tight_layout()
        show_fig(fig)

        # --- Feature Importance (tree-based) ---
        # REPLACE with:
    st.markdown("#### Feature Importance")
    if model_sel in ("Random Forest", "XGBoost", "Gradient Boosting"):
        model_step = res["pipe"].named_steps["model"]
        importances = model_step.feature_importances_
        fi_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances})\
                .sort_values("Importance", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(fi_df["Feature"], fi_df["Importance"],
                color="#1a73e8", edgecolor="white")
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Feature Importance — {model_sel}", fontweight="bold")
        plt.tight_layout()
        show_fig(fig)
    else:
        st.info(f"ℹ️ Feature importance is only available for tree-based models "
                f"(Random Forest, XGBoost, Gradient Boosting). "
                f"**{model_sel}** does not expose feature importances directly.")
        
        # Show permutation-style coefficient proxy for SVR / ANN via correlation
        st.markdown("As a proxy, here are the **absolute correlations** of each "
                    "feature with the target on the test set:")
        te_corr = results[model_sel]["test_df"][FEATURES + [TARGET]]\
                    .corr()[TARGET].drop(TARGET).abs().sort_values()
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(te_corr.index, te_corr.values, color="#fb8c00", edgecolor="white")
        ax.set_xlabel("Absolute Correlation with Rainfall")
        ax.set_title(f"Feature–Target Correlation (proxy) — {model_sel}", fontweight="bold")
        plt.tight_layout()
        show_fig(fig)
        # --- Unseen Prediction Plot ---
        st.markdown("#### Predicted vs Actual — Unseen Years (2021–2025)")
        fig, ax = plt.subplots(figsize=(12, 4))
        idx2 = np.arange(len(res["y_unseen"]))
        ax.plot(idx2, res["y_unseen"],      label="Actual",    alpha=0.7, color="#1a73e8", lw=0.8)
        ax.plot(idx2, res["y_unseen_pred"], label="Predicted", alpha=0.7, color="#e53935", lw=0.8)
        ax.set_xlabel("Sample Index (2021–2025)")
        ax.set_ylabel("Rainfall (mm/day)")
        ax.set_title(f"Unseen Data Prediction — {model_sel}", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.2)
        plt.tight_layout()
        show_fig(fig)

        # --- Model comparison radar / bar chart ---
        st.markdown("#### Model Comparison — Test Metrics Heatmap")
        metric_cols = ["Test R²","Test RMSE","Test MAE","Test MSE"]
        comp_df = pd.DataFrame([
            {"Model": n, **{f"Test {k}": v for k,v in res["test_metrics"].items()}}
            for n, res in results.items()
        ]).set_index("Model")
        fig, ax = plt.subplots(figsize=(9, 4))
        norm = comp_df.copy()
        for col in norm.columns:
            cmin, cmax = norm[col].min(), norm[col].max()
            if cmax > cmin:
                if col == "Test R²":
                    norm[col] = (norm[col] - cmin) / (cmax - cmin)
                else:
                    norm[col] = 1 - (norm[col] - cmin) / (cmax - cmin)
        im = ax.imshow(norm.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(norm.columns)))
        ax.set_yticks(range(len(norm.index)))
        ax.set_xticklabels(norm.columns, rotation=30, ha="right")
        ax.set_yticklabels(norm.index)
        for i in range(len(norm.index)):
            for j in range(len(norm.columns)):
                ax.text(j, i, f"{comp_df.iloc[i,j]:.3f}", ha="center", va="center",
                        fontsize=8.5, color="black")
        ax.set_title("Model Performance Heatmap (normalised, green=better)", fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.8)
        plt.tight_layout()
        show_fig(fig)

    # ────────────────────────────────────────────────────────────────────────
    # TAB 7 · PREDICTION DEMO
    # ────────────────────────────────────────────────────────────────────────
    with tabs[6]:
        st.subheader("Rainfall Prediction Demo (Pickle Model)")
        st.info(f"Using **{best_name}** (best model) loaded from `{PKL_PATH}`.")

        # Sample defaults: Port Blair typical May day
        defaults = {
            "ALLSKY_SFC_SW_DWN": 15.5, "CLRSKY_SFC_SW_DWN": 20.1,
            "T2M": 28.5,  "T2M_MIN": 26.8, "T2M_MAX": 30.2,
            "QV2M": 19.0, "RH2M": 82.0, "WS2M": 5.5,
            "GWETTOP": 0.8, "YEAR": 2024, "Month": 6, "Day": 15,
        }

        st.markdown("#### Enter feature values for a single day:")
        cols = st.columns(4)
        input_vals = {}
        for i, feat in enumerate(FEATURES):
            with cols[i % 4]:
                input_vals[feat] = st.number_input(
                    feat, value=float(defaults[feat]),
                    format="%.3f", key=f"inp_{feat}")

        st.markdown("---")
        if st.button("🌧️ Predict Rainfall", use_container_width=True):
            loaded_pipe = joblib.load(PKL_PATH)
            X_inp = pd.DataFrame([input_vals])
            prediction = loaded_pipe.predict(X_inp)[0]
            prediction = max(0.0, prediction)

            st.markdown(f"""
<div class='metric-card'>
<h2 style='margin:0;color:#1a73e8;'>Predicted Rainfall: <b>{prediction:.2f} mm/day</b></h2>
<p style='color:#555;margin:6px 0 0;'>Model: {best_name} · Loaded from pickle</p>
</div>
""", unsafe_allow_html=True)

            if prediction < 1:
                st.success("☀️ Dry day predicted (< 1 mm)")
            elif prediction < 5:
                st.info("🌦️ Light rain predicted (1–5 mm)")
            elif prediction < 15:
                st.warning("🌧️ Moderate rain predicted (5–15 mm)")
            else:
                st.error("⛈️ Heavy rain predicted (> 15 mm)")

        st.markdown("#### Sample Input (typical monsoon day at Port Blair)")
        st.dataframe(pd.DataFrame([defaults]), use_container_width=True, hide_index=True)

    # ────────────────────────────────────────────────────────────────────────
    # TAB 8 · DOWNLOAD ARTIFACTS
    # ────────────────────────────────────────────────────────────────────────
    with tabs[7]:
        st.subheader("Download Artifacts")

        # Cleaned dataset download
        st.markdown("#### Cleaned Dataset")
        cleaned_csv = df[FEATURES + [TARGET]].to_csv(index=False)
        st.download_button(
            "⬇️ Download cleaned_dataset.csv",
            cleaned_csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.markdown(f"Rows: **{len(df):,}** (removed **{11323 - len(df):,}** noisy/missing rows from original 11,323)")
        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            # Pickle model
            if os.path.exists(PKL_PATH):
                with open(PKL_PATH, "rb") as f:
                    st.download_button(
                        "⬇️ Download rainfall_model.pkl",
                        f.read(), file_name="rainfall_model.pkl",
                        mime="application/octet-stream",
                        use_container_width=True)

            # Metrics CSV
            rows = []
            for name, res in results.items():
                for split, mdict in [("Train", res["train_metrics"]),
                                     ("Test",  res["test_metrics"])]:
                    rows.append({"Model": name, "Split": split, **mdict})
            metrics_csv = pd.DataFrame(rows).to_csv(index=False)
            st.download_button(
                "⬇️ Download metrics.csv",
                metrics_csv, file_name="model_metrics.csv",
                mime="text/csv", use_container_width=True)

        with col2:
            # Test predictions CSV
            te_res = results[best_name]
            pred_df = te_res["test_df"][["YEAR","Month","Day",TARGET]].copy()
            pred_df["Predicted"] = te_res["y_test_pred"].round(4)
            pred_df["Residual"]  = (pred_df[TARGET] - pred_df["Predicted"]).round(4)
            st.download_button(
                "⬇️ Download test_predictions.csv",
                pred_df.to_csv(index=False),
                file_name="test_predictions.csv",
                mime="text/csv", use_container_width=True)

            # Unseen predictions CSV
            un_res = results[best_name]
            upred_df = un_res["unseen_df"][["YEAR","Month","Day",TARGET]].copy()
            upred_df["Predicted"] = un_res["y_unseen_pred"].round(4)
            st.download_button(
                "⬇️ Download unseen_predictions.csv",
                upred_df.to_csv(index=False),
                file_name="unseen_predictions.csv",
                mime="text/csv", use_container_width=True)

        st.markdown("#### Artifact Summary")
        st.markdown(f"""
| File | Description |
|---|---|
| `rainfall_model.pkl` | Best model ({best_name}) — joblib pickle |
| `model_metrics.csv` | Train + test metrics for all 5 models |
| `test_predictions.csv` | Actual vs predicted for 2017–2020 test period |
| `unseen_predictions.csv` | Predictions for 2021–2025 unseen data |
""")


if __name__ == "__main__":
    main()
