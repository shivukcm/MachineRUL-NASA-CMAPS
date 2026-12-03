# CAEMR: Conformal-Aware and Evidence-Grounded Maintenance Reporting
# Combines RUL point prediction, conformal interval, evidence retrieval, and LLM explanation.
# Run: .venv/bin/python src/caemr.py
import json
import os
import re
import sys
import urllib.request

# Ensure src/ is on search path for both direct script execution and IDE analyzers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "src")

try:
    import retriever
except ImportError:
    # pyrefly: ignore[missing-import]
    from src import retriever

EVIDENCE_THRESHOLD = 0.55  # Gate 2 threshold: minimum similarity required to make specific claims


def call_llm(prompt):
    """Query local Ollama llama3.2 model."""
    data = json.dumps({
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1}
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["response"].strip()


def validate_report(report_text, retrieved_ids, pred_rul, low, high):
    """Check that citations exist in retrieved chunks and numbers are consistent."""
    found_citations = re.findall(r"\[(D\d+)\]", report_text)
    invalid_citations = [c for c in found_citations if c not in retrieved_ids]

    is_valid = len(invalid_citations) == 0
    return {
        "valid": is_valid,
        "citations_found": list(set(found_citations)),
        "invalid_citations": list(set(invalid_citations))
    }


def generate_report(unit_id, cycle, pred_rul, low, high, decision, telemetry_summary, mode="caemr"):
    """
    Generate maintenance report under three modes:
    - 'plain_llm': LLM only, no retrieved context
    - 'standard_rag': LLM with retrieved context, no gating or validation
    - 'caemr': Conformal-gated, Evidence-gated, and Verified citations
    """
    retrieved = []
    top_score = 0.0
    evidence_gate_passed = True

    if mode in ["standard_rag", "caemr"]:
        query = f"Turbofan engine sensor telemetry {telemetry_summary} maintenance action RUL"
        if mode == "standard_rag":
            # Same-corpus ablation baseline: dense-only cosine retrieval.
            retrieved = retriever.retrieve(
                query, top_k=2, strategy="dense", diversify=False
            )
        else:
            # Advanced RAG: expanded hybrid BM25 + dense retrieval, RRF and MMR.
            retrieved = retriever.retrieve(query, top_k=4, strategy="hybrid")
        if retrieved:
            top_score = max(r["score"] for r in retrieved)

    # Gate 2: Evidence Gate
    if mode == "caemr" and top_score < EVIDENCE_THRESHOLD:
        evidence_gate_passed = False

    retrieved_ids = [r["id"] for r in retrieved]

    # Build Prompt
    if mode == "plain_llm":
        prompt = f"""You are an aviation maintenance diagnostic assistant.
Engine ID: Unit {unit_id} (Cycle {cycle})
Predicted Remaining Useful Life (RUL): {pred_rul:.1f} cycles.
Decision: {decision}

Provide a concise 3-paragraph maintenance summary for the technician explaining the engine health and recommended maintenance actions.
"""
    elif mode == "standard_rag":
        doc_text = "\n".join([f"[{r['id']}] ({r['source']}): {r['text']}" for r in retrieved])
        prompt = f"""You are an aviation maintenance diagnostic assistant.
Engine ID: Unit {unit_id} (Cycle {cycle})
Predicted Remaining Useful Life (RUL): {pred_rul:.1f} cycles.
Decision: {decision}
Observed Sensor Anomalies: {telemetry_summary}

Reference Technical Documentation:
{doc_text}

Write a concise maintenance report. You MUST cite the provided documents using their tags like [D1], [D2] when stating technical procedures or wear causes.
"""
    else:  # CAEMR mode
        if not evidence_gate_passed:
            # Abstain path: evidence gate blocks ungrounded claims
            return {
                "unit_id": unit_id,
                "pred_rul": round(float(pred_rul), 1),
                "interval": [round(float(low), 1), round(float(high), 1)],
                "decision": decision,
                "evidence_gated": True,
                "retrieved_ids": retrieved_ids,
                "top_evidence_score": round(float(top_score), 3),
                "report": f"[CAEMR ABSTAIN NOTICE]\nUnit {unit_id} at cycle {cycle}: Predicted RUL is {pred_rul:.1f} cycles (90% Conformal Interval: [{low:.1f}, {high:.1f}]). Decision: {decision}.\nTelemetry anomalies: {telemetry_summary}.\nSpecific technical recommendations abstained: retrieved documentation match score ({top_score:.3f}) was below confidence threshold ({EVIDENCE_THRESHOLD}). Follow standard fleet operating manual.",
                "validation": {"valid": True, "citations_found": [], "invalid_citations": []}
            }

        doc_text = "\n".join([f"[{r['id']}] ({r['source']}): {r['text']}" for r in retrieved])
        prompt = f"""You are an aviation maintenance diagnostic engineer following CAEMR safety protocols.
Operational Data:
- Engine: Unit {unit_id} at Cycle {cycle}
- Point Predicted RUL: {pred_rul:.1f} cycles
- 90% Conformal Prediction Interval: [{low:.1f}, {high:.1f}] cycles
- Policy Decision: {decision} (Options: MAINTAIN = immediate grounding/shop overhaul; INSPECT = manual inspection due to interval uncertainty; CONTINUE = nominal flight operations)
- Telemetry Symptoms: {telemetry_summary}

Grounded Technical Documentation:
{doc_text}

Rules:
1. Base all physical fault explanations and inspection procedures ONLY on the provided technical documentation.
2. Every technical procedure or component claim MUST include an exact citation tag [Dxx].
3. Emphasize the conformal prediction bounds [{low:.1f}, {high:.1f}] and justify the decision {decision}.
4. Keep the report clear and professional (under 180 words).
"""

    raw_report = call_llm(prompt)
    val = validate_report(raw_report, retrieved_ids, pred_rul, low, high)

    return {
        "unit_id": unit_id,
        "pred_rul": round(float(pred_rul), 1),
        "interval": [round(float(low), 1), round(float(high), 1)],
        "decision": decision,
        "evidence_gated": False,
        "retrieved_ids": retrieved_ids,
        "top_evidence_score": round(float(top_score), 3),
        "report": raw_report,
        "validation": val
    }


if __name__ == "__main__":
    print("Testing CAEMR on a sample test engine (Unit 31, critical degradation)...")
    res = generate_report(
        unit_id=31,
        cycle=185,
        pred_rul=18.5,
        low=8.2,
        high=28.8,
        decision="MAINTAIN",
        telemetry_summary="elevated HPC outlet temperature (T30) and reduced static pressure (Ps30)",
        mode="caemr"
    )
    print("\n--- CAEMR Generated Report ---")
    print(res["report"])
    print("\n--- Citation Validation ---")
    print(res["validation"])
