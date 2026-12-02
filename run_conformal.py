import json, os, sys
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)
import rul

RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
ALPHA, H = 0.1, 30

path = os.path.join(RESULTS, "rq1_baselines.json")
CAP = 130
if os.path.exists(path):
    with open(path) as f:
        CAP = json.load(f)["results"]["GBR"]["chosen_cap"]

def gbr():
    return GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=0
    )

def cap(y):
    return np.minimum(y, CAP) if CAP is not None else y

def predict(model, X):
    return np.maximum(model.predict(X), 0)

def rates(d, need):
    missed = np.mean(d[need] == "C") if need.any() else None
    unnecessary = np.mean(d[~need] == "M") if (~need).any() else None
    return {"missed": missed, "unnecessary": unnecessary, "inspect": np.mean(d == "I")}

def point(p, margin=0):
    return np.where(p - margin <= H, "M", "C")

def interval(lo, hi):
    return np.where(hi <= H, "M", np.where(lo > H, "C", "I"))

train, test, test_rul = rul.load_data()
train = rul.add_rul(train)
sensors = rul.get_sensors(train)
X = rul.make_features(train, sensors)
y, units = train["rul"].to_numpy(), train["unit"].to_numpy()
fit_units, cal_units = rul.split_engines(units)
fit = np.isin(units, fit_units)

model = gbr()
model.fit(X.loc[fit], cap(y[fit]))

Xf, yf, uf = X.loc[fit], y[fit], units[fit]
errors = np.zeros(len(yf))
for a, b in GroupKFold(n_splits=5).split(Xf, yf, uf):
    m = gbr()
    m.fit(Xf.iloc[a], cap(yf[a]))
    errors[b] = abs(yf[b] - predict(m, Xf.iloc[b]))

sigma_model = RandomForestRegressor(
    n_estimators=100, min_samples_leaf=30, n_jobs=-1, random_state=0
)
sigma_model.fit(Xf, errors)
sigma = lambda data: np.maximum(sigma_model.predict(data), 1)

rng = np.random.default_rng(1)
rows = []
cycles = train["cycle"].to_numpy()
for u in cal_units:
    idx = np.where((units == u) & (y <= 150) & (cycles >= 31))[0]
    if not len(idx):
        raise ValueError(f"No calibration rows for engine {u}")
    rows.append(rng.choice(idx))

Xc, yc = X.iloc[rows], y[rows]
pc, sc = predict(model, Xc), sigma(Xc)
scores = np.sort(abs(yc - pc) / sc)
rank = int(np.ceil((len(scores) + 1) * (1 - ALPHA)))
q = scores[rank - 1] if rank <= len(scores) else float("inf")

Xt_all = rul.make_features(test, sensors)
last = (test.groupby("unit")["cycle"].transform("max") == test["cycle"]).to_numpy()
Xt = Xt_all.loc[last]
true = np.asarray(test_rul).reshape(-1)
if len(Xt) != len(true):
    raise ValueError("Test engines and RUL labels do not match")

pred, st = predict(model, Xt), sigma(Xt)
low, high = np.maximum(pred - q * st, 0), pred + q * st
covered, need = (true >= low) & (true <= high), true <= H

margin = next(
    (m for m in range(501)
     if rates(point(pc, m), yc <= H)["missed"] is not None
     and rates(point(pc, m), yc <= H)["missed"] <= 0.05),
    0
)

policies = {
    "point": point(pred),
    "point+margin": point(pred, margin),
    "interval_2way": np.where(low <= H, "M", "C"),
    "interval_3way": interval(low, high)
}

rng = np.random.default_rng(2)
boot = rng.integers(0, len(true), size=(1000, len(true)))

def ci(values):
    v = [x for x in values if x is not None]
    return np.percentile(v, [2.5, 97.5]).tolist() if v else [None, None]

out = {
    "q": float(q), "margin": margin, "H": H, "cap": CAP,
    "n_cal": len(scores),
    "coverage": {
        "value": float(covered.mean()),
        "ci95": ci([covered[b].mean() for b in boot])
    },
    "mean_width": float(np.mean(high - low)),
    "policies": {}
}

for name, d in policies.items():
    r = rates(d, need)
    out["policies"][name] = {
        "rates": r,
        "ci95": {
            k: ci([rates(d[b], need[b])[k] for b in boot])
            for k in r
        }
    }
    print(name, r)

def tradeoff(d):
    missed = int(np.sum((d == "C") & need))
    cost = float((np.sum((d == "M") & ~need) + np.sum(d == "I")) / len(true))
    return missed, cost

margin_curve = [
    (*tradeoff(point(pred, m)), m) for m in range(120)
]
interval_curve = [
    (*tradeoff(interval(np.maximum(pred - k*q*st, 0), pred + k*q*st)), float(k))
    for k in np.arange(0, 2.01, 0.05)
]

def best(curve, allowed):
    valid = [x for x in curve if x[0] <= allowed]
    return min(valid, key=lambda x: x[1]) if valid else None

out["tradeoff"] = {
    f"{n} missed": {
        "margin": best(margin_curve, n),
        "interval_3way": best(interval_curve, n)
    }
    for n in [0, 1, 2, 3]
}
out["tradeoff_note"] = "Retrospective test-set analysis; not for policy selection."

with open(os.path.join(RESULTS, "rq2_conformal.json"), "w") as f:
    json.dump(out, f, indent=2)

print("Coverage:", round(out["coverage"]["value"] * 100, 2), "%")
print("Mean width:", round(out["mean_width"], 2))
print("Saved: results/rq2_conformal.json")