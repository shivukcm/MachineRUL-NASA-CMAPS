# Save trained GBR and conformal uncertainty models to data/model_bundle.pkl for fast inference
# Run: python train_and_save_model.py
import json
import os
import pickle
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold
import rul

print("Training production RUL model bundle...")
train, test, test_rul = rul.load_data()
train = rul.add_rul(train)
sensors = rul.get_sensors(train)
X = rul.make_features(train, sensors)
y = train["rul"].values
units = train["unit"].values

CAP = 130
ALPHA = 0.1
H = 30

fit_units, cal_units = rul.split_engines(units)
is_fit = np.isin(units, fit_units) # pyright: ignore[reportArgumentType]
is_cal = np.isin(units, cal_units) # pyright: ignore[reportArgumentType]

# 1. Train primary RUL model
model = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
model.fit(X[is_fit], np.minimum(y[is_fit], CAP)) # pyright: ignore[reportCallIssue, reportArgumentType]

# 2. Train error difficulty model
Xf, yf, uf = X[is_fit], y[is_fit], units[is_fit]
oof_error = np.zeros(len(yf))
for tr_idx, te_idx in GroupKFold(n_splits=5).split(Xf, yf, uf): # pyright: ignore[reportArgumentType]
    m = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
    m.fit(Xf.iloc[tr_idx], np.minimum(yf[tr_idx], CAP)) # pyright: ignore[reportCallIssue, reportArgumentType]
    oof_error[te_idx] = np.abs(yf[te_idx] - m.predict(Xf.iloc[te_idx]))

sigma_model = RandomForestRegressor(n_estimators=100, min_samples_leaf=30, n_jobs=-1, random_state=0)
sigma_model.fit(Xf, oof_error)

# 3. Compute calibration quantile
np.random.seed(1)
cal_rows = []
for u in cal_units:
    idx = np.where(units == u)[0]
    idx = idx[(y[idx] <= 150) & (train["cycle"].values[idx] >= 31)] # pyright: ignore[reportOperatorIssue]
    for k in range(20):
        cal_rows.append(idx[np.random.randint(0, len(idx))])
cal_rows = np.array(cal_rows)
Xc, yc = X.iloc[cal_rows], y[cal_rows]
pred_c = model.predict(Xc)
sigma_c = np.maximum(sigma_model.predict(Xc), 1.0)
scores = np.abs(yc - pred_c) / sigma_c
n = len(scores)
q = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))

bundle = {
    "model": model,
    "sigma_model": sigma_model,
    "q": q,
    "sensors": sensors,
    "CAP": CAP,
    "H": H
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(BASE_DIR, "data")
os.makedirs(data_dir, exist_ok=True)
bundle_path = os.path.join(data_dir, "model_bundle.pkl")
with open(bundle_path, "wb") as f:
    pickle.dump(bundle, f)

print(f"Model bundle saved to {bundle_path} (q={q:.2f}, sensors={len(sensors)})")
