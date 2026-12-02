# Helper functions for the RUL project (CMAPSS FD001)
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE_DIR, "data", "raw", "CMAPSSData") + os.sep
columns = ["unit", "cycle", "op1", "op2", "op3"]
for i in range(1, 22):
    columns.append("s" + str(i))


def load_data():
    train = pd.read_csv(DATA + "train_FD001.txt", sep=r"\s+", header=None, names=columns)
    test = pd.read_csv(DATA + "test_FD001.txt", sep=r"\s+", header=None, names=columns)
    test_rul = np.loadtxt(DATA + "RUL_FD001.txt")
    return train, test, test_rul


def add_rul(train):
    # RUL = last cycle of the engine - current cycle
    last_cycle = train.groupby("unit")["cycle"].transform("max")
    train["rul"] = last_cycle - train["cycle"]
    return train


def get_sensors(train):
    # keep only sensors that change (constant sensors are useless)
    sensors = []
    for c in columns:
        if c.startswith("s") and train[c].std() > 0.00000001:
            sensors.append(c)
    return sensors


def make_features(df, sensors):
    # current sensor values + average of last 5 cycles + cycle number
    X = df[sensors].copy()
    for s in sensors:
        X[s + "_avg"] = df.groupby("unit")[s].transform(lambda x: x.rolling(5, min_periods=1).mean())
    X["cycle"] = df["cycle"]
    return X


def split_engines(units):
    # split by engine so one engine is never in both train and validation
    np.random.seed(0)
    all_units = np.random.permutation(np.unique(units))
    n_val = int(len(all_units) * 0.2)
    return all_units[n_val:], all_units[:n_val]


def phm_score(pred, true):
    # d > 0 means we predicted too late, which is penalised more
    d = pred - true
    score = 0
    for x in d:
        if x < 0:
            score += np.exp(-x / 13) - 1
        else:
            score += np.exp(x / 10) - 1
    return score


def get_metrics(pred, true):
    error = pred - true
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    return {"MAE": mae, "RMSE": rmse, "PHM": phm_score(pred, true)}
