# Predict Remaining Useful Life (RUL) and generate maintenance decisions for any engine
# Usage:
#   python predict.py --unit 31
#   python predict.py --file data/sample_new_engine.csv
#   python predict.py  (interactive prompt)

import argparse
import os
import pickle
import sys
import numpy as np
import pandas as pd

import caemr
import rul

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "data", "model_bundle.pkl")


def load_bundle():
    if not os.path.exists(BUNDLE_PATH):
        print("Trained model bundle not found. Training once now...")
        python_bin = sys.executable
        train_script = os.path.join(BASE_DIR, "train_and_save_model.py")
        os.system(f'"{python_bin}" "{train_script}"')
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)


def analyze_sensor_symptoms(latest_row, sensors):
    symptoms = []
    # Key physical indicators for C-MAPSS turbofans:
    if "s3" in sensors and latest_row["s3"] > 1580:
        symptoms.append("elevated HPC outlet temperature (T30)")
    if "s11" in sensors and latest_row["s11"] < 47.3:
        symptoms.append("reduced static pressure at HPC outlet (Ps30)")
    if "s4" in sensors and latest_row["s4"] > 1400:
        symptoms.append("high LPT outlet temperature (T50)")
    if "s9" in sensors and latest_row["s9"] > 9070:
        symptoms.append("elevated core rotor speed (Nc)")
    if not symptoms:
        symptoms.append("stable baseline core speeds and nominal pressures")
    return ", ".join(symptoms)


def predict_engine(df, unit_id=None):
    """Takes a DataFrame containing recent cycles of an engine, predicts RUL and runs CAEMR."""
    bundle = load_bundle()
    model = bundle["model"]
    sigma_model = bundle["sigma_model"]
    q = bundle["q"]
    sensors = bundle["sensors"]
    H = bundle["H"]

    if "unit" not in df.columns:
        df["unit"] = 1 if unit_id is None else unit_id

    # Compute causal rolling features
    features = rul.make_features(df, sensors)
    latest_feature = features.tail(1)
    latest_raw = df.tail(1).iloc[0]

    unit = int(latest_raw.get("unit", 1 if unit_id is None else unit_id))
    current_cycle = int(latest_raw["cycle"])

    # 1. Point Prediction
    pred_rul = float(model.predict(latest_feature)[0])

    # 2. Conformal 90% Uncertainty Bounds
    sigma = float(np.maximum(sigma_model.predict(latest_feature)[0], 1.0))
    low = float(np.maximum(pred_rul - q * sigma, 0.0))
    high = float(pred_rul + q * sigma)

    # 3. 3-Way Policy Decision
    if high <= H:
        decision = "MAINTAIN"
    elif low > H:
        decision = "CONTINUE"
    else:
        decision = "INSPECT"

    # 4. Telemetry Analysis
    symptoms = analyze_sensor_symptoms(latest_raw, sensors)

    print("\n=======================================================")
    print(f" DIAGNOSTIC ASSESSMENT: Engine Unit {unit} (Cycle {current_cycle})")
    print("=======================================================")
    print(f"Point Predicted RUL:       {pred_rul:.1f} flight cycles")
    print(f"90% Conformal Interval:    [{low:.1f}, {high:.1f}] cycles (Uncertainty: ±{q*sigma:.1f})")
    print(f"Maintenance Decision:      [{decision}]")
    print(f"Telemetry Symptoms:        {symptoms}")
    print("=======================================================\n")

    print("Generating grounded technical report with local Llama 3.2...")
    res = caemr.generate_report(
        unit_id=unit,
        cycle=current_cycle,
        pred_rul=pred_rul,
        low=low,
        high=high,
        decision=decision,
        telemetry_summary=symptoms,
        mode="caemr"
    )

    print("\n--- CAEMR VERIFIED DIAGNOSTIC REPORT ---")
    print(res["report"])
    print("\n--- CITATION VALIDATION ---")
    print(res["validation"])
    print("=======================================================\n")
    return res


def main():
    parser = argparse.ArgumentParser(description="MachineRUL-AI Prediction Interface")
    parser.add_argument("--unit", type=int, help="Engine Unit ID from test fleet (e.g., 1 to 100)")
    parser.add_argument("--file", type=str, help="Path to CSV or TXT file containing engine sensor data")
    args = parser.parse_args()

    if args.unit is not None:
        # Load from official dataset
        _, test, test_rul = rul.load_data()
        engine_df = test[test["unit"] == args.unit].copy()
        if len(engine_df) == 0:
            print(f"Error: Engine Unit {args.unit} not found in dataset.")
            sys.exit(1)
        true_rul = test_rul[args.unit - 1]
        print(f"Loaded Engine Unit {args.unit} ({len(engine_df)} cycles recorded). True Test RUL is {true_rul:.0f} cycles.")
        predict_engine(engine_df, unit_id=args.unit)

    elif args.file is not None:
        file_path = args.file
        if not os.path.exists(file_path):
            candidate = os.path.join(BASE_DIR, args.file)
            if os.path.exists(candidate):
                file_path = candidate
            else:
                print(f"Error: File '{args.file}' not found.")
                sys.exit(1)
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_csv(file_path, sep=r"\s+", header=None, names=rul.columns)
        print(f"Loaded custom machine data from '{file_path}' ({len(df)} cycles recorded).")
        predict_engine(df)

    else:
        # Interactive mode
        print("=== MachineRUL-AI Interactive Prediction Mode ===")
        user_input = input("Enter Engine Unit ID (1-100) or path to CSV file: ").strip()
        if user_input.isdigit():
            u = int(user_input)
            _, test, _ = rul.load_data()
            engine_df = test[test["unit"] == u].copy()
            predict_engine(engine_df, unit_id=u)
        else:
            fpath = user_input
            if not os.path.exists(fpath):
                candidate = os.path.join(BASE_DIR, user_input)
                if os.path.exists(candidate):
                    fpath = candidate
            if os.path.exists(fpath):
                df = pd.read_csv(fpath) if fpath.endswith(".csv") else pd.read_csv(fpath, sep=r"\s+", header=None, names=rul.columns)
                predict_engine(df)
            else:
                print("Invalid input. Please provide a valid engine number or CSV path.")


if __name__ == "__main__":
    main()
