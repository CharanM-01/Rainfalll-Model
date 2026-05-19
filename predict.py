"""
predict.py
==========
Load the saved pickle model and make a rainfall prediction.

Usage:
    python predict.py
    python predict.py --pkl rainfall_model.pkl

Or pass custom values:
    python predict.py \\
        --ALLSKY_SFC_SW_DWN 15.5 \\
        --CLRSKY_SFC_SW_DWN 20.1 \\
        --T2M 28.5 --T2M_MIN 26.8 --T2M_MAX 30.2 \\
        --QV2M 19.0 --RH2M 82.0 --WS2M 5.5 \\
        --GWETTOP 0.8 --YEAR 2024 --Month 6 --Day 15
"""

import argparse
import pandas as pd
import joblib

FEATURES = [
    "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN",
    "T2M", "T2M_MIN", "T2M_MAX",
    "QV2M", "RH2M", "WS2M", "GWETTOP",
    "YEAR", "Month", "Day"
]

# Sample sensible defaults (typical June day, Port Blair)
SAMPLE = {
    "ALLSKY_SFC_SW_DWN": 15.5,
    "CLRSKY_SFC_SW_DWN": 20.1,
    "T2M":     28.5,
    "T2M_MIN": 26.8,
    "T2M_MAX": 30.2,
    "QV2M":    19.0,
    "RH2M":    82.0,
    "WS2M":    5.5,
    "GWETTOP": 0.8,
    "YEAR":    2024,
    "Month":   6,
    "Day":     15,
}


def classify_rain(mm: float) -> str:
    if mm < 0.1:  return "No rain"
    if mm < 1:    return "Trace"
    if mm < 5:    return "Light rain"
    if mm < 15:   return "Moderate rain"
    if mm < 35:   return "Heavy rain"
    return "Extreme rain"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", default="rainfall_model.pkl")
    for feat in FEATURES:
        parser.add_argument(f"--{feat}", type=float, default=SAMPLE[feat])
    args = parser.parse_args()

    print(f"📂 Loading model: {args.pkl}")
    pipe = joblib.load(args.pkl)
    print(f"   Model type: {type(pipe.named_steps['model']).__name__}")

    row = {feat: getattr(args, feat) for feat in FEATURES}
    X = pd.DataFrame([row])

    prediction = max(0.0, pipe.predict(X)[0])

    print("\n📥 Input features:")
    for k, v in row.items():
        print(f"   {k:<25}: {v}")

    print(f"\n🌧️  Predicted Rainfall : {prediction:.4f} mm/day")
    print(f"   Category          : {classify_rain(prediction)}")


if __name__ == "__main__":
    main()
