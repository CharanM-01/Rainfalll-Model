# 🌧️ Port Blair Rainfall Prediction Dashboard

A full-stack ML dashboard for daily rainfall prediction using NASA POWER climate data.

## Folder Structure

```
rainfall_project/
├── app.py               ← Streamlit dashboard (main entry)
├── train_pipeline.py    ← Standalone training script
├── predict.py           ← CLI prediction from saved pickle
├── requirements.txt     ← Python dependencies
├── README.md
└── Port Blair.csv       ← Place dataset here (not included in repo)
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place the dataset
Copy `Port Blair.csv` into the project root (same folder as `app.py`).

### 3. Run the Streamlit dashboard
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

### 4. (Optional) Run standalone training only
```bash
python train_pipeline.py
# or specify paths:
python train_pipeline.py --csv "Port Blair.csv" --out rainfall_model.pkl --plots plots/
```

### 5. (Optional) Predict from CLI
```bash
python predict.py                          # uses sample defaults
python predict.py --T2M 29 --RH2M 90 ...  # custom values
```

---

## Dataset

- **Source**: NASA POWER (Prediction of Worldwide Energy Resources)
- **Location**: Port Blair, Andaman & Nicobar Islands (Lat 11.6622, Lon 92.6803)
- **Resolution**: Daily
- **Coverage**: 1995–2025

### Features Used

| Feature | Description | Unit |
|---|---|---|
| ALLSKY_SFC_SW_DWN | All-sky surface shortwave downward irradiance | MJ/m²/day |
| CLRSKY_SFC_SW_DWN | Clear-sky surface shortwave downward irradiance | MJ/m²/day |
| T2M | Temperature at 2m | °C |
| T2M_MIN | Min temperature at 2m | °C |
| T2M_MAX | Max temperature at 2m | °C |
| QV2M | Specific humidity at 2m | g/kg |
| RH2M | Relative humidity at 2m | % |
| WS2M | Wind speed at 2m | m/s |
| GWETTOP | Surface soil wetness | unitless (0–1) |
| YEAR | Year | – |
| Month | Month (1–12) | – |
| Day | Day of month (1–31) | – |
| **PRECTOTCORR** | **Daily rainfall (TARGET)** | **mm/day** |

---

## Models Trained

| Model | Library |
|---|---|
| Random Forest | scikit-learn |
| XGBoost | xgboost |
| SVR (RBF kernel) | scikit-learn |
| Gradient Boosting | scikit-learn |
| ANN / MLP | scikit-learn |

All models use a **StandardScaler** inside a sklearn **Pipeline**. Scaler is fitted on the training set only.

---

## Year-wise Split

| Split | Years | Purpose |
|---|---|---|
| Training | 1995–2016 | Fit all models |
| Testing | 2017–2020 | Evaluate and rank models |
| Unseen / Demo | 2021–2025 | Final generalisation check |

> ⚠️ No random `train_test_split` is used. Splitting by year prevents data leakage and is climatologically meaningful.

---

## Evaluation Metrics

For each model, the dashboard reports:
- **R²** (coefficient of determination)
- **RMSE** (root mean squared error)
- **MAE** (mean absolute error)
- **MSE** (mean squared error)

The **best model** is selected automatically by:
1. Highest test R² (primary)
2. Lowest test RMSE (tiebreaker)

---

## Output Artifacts

| File | Description |
|---|---|
| `rainfall_model.pkl` | Best model saved as joblib pickle |
| `model_metrics.csv` | All model metrics (downloadable from dashboard) |
| `test_predictions.csv` | Test-set actual vs predicted |
| `unseen_predictions.csv` | 2021–2025 predictions |
| `plots/*.png` | Saved visualisations (from train_pipeline.py) |

---

## Dashboard Tabs

1. **Dataset Overview** — shape, stats, distribution, monthly bar chart
2. **Preprocessing** — cleaning steps, split summary, correlation heatmap
3. **Model Training** — hyperparameter table, training status
4. **Evaluation Metrics** — full metrics table + comparison charts
5. **Best Model** — auto-selected winner, ranking table
6. **Visualizations** — actual vs predicted, scatter, residuals, feature importance, time-series, unseen predictions, heatmap
7. **Prediction Demo** — interactive pickle-based single-day prediction
8. **Download Artifacts** — download pkl, metrics CSV, predictions CSV
