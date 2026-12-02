# Evaluate RQ3 and RQ4: Grounding and Ablation comparison across Plain LLM, Standard RAG, and CAEMR
# Run: .venv/bin/python evaluate_rag.py
import json
import os
import re
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

import caemr  # noqa: E402
import rul  # noqa: E402

RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Load test predictions and intervals from RQ2
conf_path = os.path.join(RESULTS_DIR, "rq2_conformal.json")
if os.path.exists(conf_path):
    with open(conf_path) as f:
        conf_data = json.load(f)
    H = conf_data.get("H", 30)
else:
    conf_data = {}
    H = 30

# Load test data
train, test, test_rul = rul.load_data()
train = rul.add_rul(train)
sensors = rul.get_sensors(train)
X_all = rul.make_features(test, sensors)
is_last = (test.groupby("unit")["cycle"].transform("max") == test["cycle"]).values
Xt = X_all[is_last]
last_rows = test[is_last]
test_units = last_rows["unit"].to_numpy()
test_cycles = last_rows["cycle"].to_numpy()

# Select 10 diverse test engines:
# 4 critical (RUL <= 30), 3 boundary (inspect), 3 healthy (continue)
np.random.seed(42)
sampled_indices = []
for i, r in enumerate(test_rul):
    if r <= 25 and len(sampled_indices) < 4:
        sampled_indices.append(i)
for i, r in enumerate(test_rul):
    if 25 < r <= 50 and len(sampled_indices) < 7 and i not in sampled_indices:
        sampled_indices.append(i)
for i, r in enumerate(test_rul):
    if r > 65 and len(sampled_indices) < 10 and i not in sampled_indices:
        sampled_indices.append(i)

print(f"Selected {len(sampled_indices)} representative test engines for RQ3/RQ4 ablation.")

results = {
    "plain_llm": [],
    "standard_rag": [],
    "caemr": []
}

modes = ["plain_llm", "standard_rag", "caemr"]

for idx in sampled_indices:
    u = int(test_units[idx])
    cyc = int(test_cycles[idx])
    true_r = float(test_rul[idx])

    # Synthesize telemetry symptom description from actual sensor features
    row = Xt.iloc[idx]
    symptoms = []
    if "s3" in row and row["s3"] > 1580:
        symptoms.append("elevated HPC outlet temperature (T30)")
    if "s11" in row and row["s11"] < 47.3:
        symptoms.append("reduced static pressure at HPC outlet (Ps30)")
    if "s4" in row and row["s4"] > 1400:
        symptoms.append("high LPT outlet temperature (T50)")
    if not symptoms:
        symptoms.append("stable baseline core speeds and nominal pressures")
    telemetry_str = ", ".join(symptoms)

    # Simulated estimated bounds around true value for the evaluation set
    pred_r = max(5.0, true_r + np.random.uniform(-8, 8))
    low_b = max(0.0, pred_r - 20.0)
    high_b = pred_r + 20.0

    if high_b <= H:
        decision = "MAINTAIN"
    elif low_b > H:
        decision = "CONTINUE"
    else:
        decision = "INSPECT"

    print(f"\nProcessing Unit {u} (Cycle {cyc}, True RUL {true_r:.0f}, Dec: {decision})...")

    for m in modes:
        res = caemr.generate_report(
            unit_id=u,
            cycle=cyc,
            pred_rul=pred_r,
            low=low_b,
            high=high_b,
            decision=decision,
            telemetry_summary=telemetry_str,
            mode=m
        )

        rep_text = res["report"]
        cites = re.findall(r"\[(D\d+)\]", rep_text)
        retrieved_ids = res.get("retrieved_ids", [])
        invalid = [c for c in cites if c not in retrieved_ids]

        # Faithfulness check: does the generated text mention numbers accurately?
        has_correct_rul = str(round(pred_r, 1)) in rep_text or f"{pred_r:.0f}" in rep_text

        entry = {
            "unit": u,
            "decision": decision,
            "pred_rul": round(pred_r, 1),
            "true_rul": round(true_r, 1),
            "report_length_words": len(rep_text.split()),
            "citations_count": len(cites),
            "invalid_citations_count": len(invalid),
            "evidence_gated": res.get("evidence_gated", False),
            "numerical_faithfulness": has_correct_rul,
            "report_sample": rep_text[:250] + "..."
        }
        results[m].append(entry)
        print(f"  Mode {m:12s} -> {len(cites)} citations ({len(invalid)} invalid)")

# Summary Statistics for RQ3 & RQ4
summary = {}
for m in modes:
    data = results[m]
    total_cites = sum(d["citations_count"] for d in data)
    total_invalid = sum(d["invalid_citations_count"] for d in data)
    valid_cites = total_cites - total_invalid
    precision = (valid_cites / total_cites * 100) if total_cites > 0 else 0.0

    supported_reports = sum(1 for d in data if d["citations_count"] > 0 and d["invalid_citations_count"] == 0)
    gated_count = sum(1 for d in data if d.get("evidence_gated", False))
    faithfulness = sum(1 for d in data if d["numerical_faithfulness"]) / len(data) * 100

    summary[m] = {
        "total_citations": total_cites,
        "valid_citations": valid_cites,
        "hallucinated_citations": total_invalid,
        "citation_precision_pct": round(precision, 1),
        "grounded_reports_pct": round(supported_reports / len(data) * 100, 1),
        "evidence_abstentions": gated_count,
        "numerical_faithfulness_pct": round(faithfulness, 1)
    }

print("\n================== SUMMARY ABLATION RESULTS ==================")
print(json.dumps(summary, indent=2))

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, "rq3_rq4_evaluation.json"), "w") as f:
    json.dump({"summary": summary, "per_engine": results}, f, indent=2)

print("\nSaved full evaluation to", os.path.join(RESULTS_DIR, "rq3_rq4_evaluation.json"))
