import json
import os
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

sys.path.insert(0, BASE_DIR)

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

import rul


caps = [None, 115, 125, 130, 140]


def make_model(name):

    if name == "LR":
        return LinearRegression()

    elif name == "RF":
        return RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=0
        )

    elif name == "GBR":
        return GradientBoostingRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=0
        )

    else:
        raise ValueError(f"Unknown model: {name}")


def apply_cap(y, cap):

    if cap is None:
        return y

    return np.minimum(y, cap)


def val_rmse(pred, y, units):

    keep = y <= 150

    pred = np.asarray(pred)[keep]
    true = np.asarray(y)[keep]
    engine_ids = np.asarray(units)[keep]

    if len(true) == 0:
        raise ValueError("No validation samples available.")

    unique_units, inverse, counts = np.unique(
        engine_ids,
        return_inverse=True,
        return_counts=True
    )

    weights = 1.0 / counts[inverse]

    squared_errors = (pred - true) ** 2

    weighted_mse = np.sum(
        weights * squared_errors
    ) / np.sum(weights)

    return float(np.sqrt(weighted_mse))


def main():

    print("Loading NASA C-MAPSS FD001 dataset...")

    train, test, test_rul = rul.load_data()

    train = rul.add_rul(train)

    sensors = rul.get_sensors(train)

    print("Selected sensors:", sensors)

    X = rul.make_features(train, sensors)

    y = train["rul"].to_numpy()

    units = train["unit"].to_numpy()

    train_units, val_units = rul.split_engines(units)

    is_train = np.isin(units, train_units)

    is_val = np.isin(units, val_units)

    if not np.any(is_train) or not np.any(is_val):
        raise ValueError("Training or validation split is empty.")

    print("Training engines:", len(train_units))
    print("Validation engines:", len(val_units))

    X_test_all = rul.make_features(test, sensors)

    is_last = (
        test.groupby("unit")["cycle"].transform("max")
        == test["cycle"]
    ).to_numpy()

    X_test = X_test_all.loc[is_last]

    test_rul = np.asarray(test_rul).reshape(-1)

    if len(X_test) != len(test_rul):
        raise ValueError(
            "Test engine count does not match RUL labels."
        )

    results = {}

    for name in ["LR", "RF", "GBR"]:

        print(f"\nTraining {name}...")

        val_scores = {}

        for cap in caps:

            model = make_model(name)

            y_train = apply_cap(y[is_train], cap)

            model.fit(X.loc[is_train], y_train)

            pred = model.predict(X.loc[is_val])

            pred = np.maximum(pred, 0)

            score = val_rmse(
                pred,
                y[is_val],
                units[is_val]
            )

            val_scores[str(cap)] = score

            print(
                f"Cap: {cap}, Validation RMSE: {score:.4f}"
            )

        best = min(
            val_scores,
            key=lambda key: val_scores[key]
        )

        best_cap = None if best == "None" else int(best)

        print("Best cap:", best_cap)

        model = make_model(name)

        model.fit(
            X,
            apply_cap(y, best_cap)
        )

        pred = model.predict(X_test)

        pred = np.maximum(pred, 0)

        uncapped = rul.get_metrics(
            pred,
            test_rul
        )

        capped = rul.get_metrics(
            np.minimum(pred, 125),
            np.minimum(test_rul, 125)
        )

        results[name] = {
            "val_rmse_by_cap": val_scores,
            "chosen_cap": best_cap,
            "test_vs_uncapped": uncapped,
            "test_vs_capped125": capped
        }

        print(f"\n{name} Test Results:")

        for metric, value in uncapped.items():
            print(f"{metric}: {float(value):.4f}")

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    output_path = os.path.join(
        RESULTS_DIR,
        "rq1_baselines.json"
    )

    with open(output_path, "w") as f:

        json.dump(
            {
                "sensors": sensors,
                "results": results
            },
            f,
            indent=2,
            default=float
        )

    print("\nResults saved successfully!")
    print("File:", output_path)


if __name__ == "__main__":
    main()