# MachineRUL-AI

**An Evidence-Grounded and Uncertainty-Aware Framework for Remaining Useful Life Prediction and Maintenance Decision Support**

MachineRUL-AI is a research-grade framework combining machine learning for turbofan Remaining Useful Life (RUL) estimation with conformal prediction uncertainty intervals, an evidence-gated retrieval augmented generation (RAG) system, and local LLM verification.

---

## 1. Research Questions (RQs)

* **RQ1 (RUL Regression Accuracy):** How accurately do Linear Regression, Random Forest, and Gradient Boosting Regressors predict Remaining Useful Life on NASA C-MAPSS FD001 under engine-grouped cross-validation, and how does validation-selected piecewise-linear RUL capping affect generalisation?
* **RQ2 (Reliability & Maintenance Decisions):** Do engine-grouped, locally adaptive conformal intervals achieve nominal coverage (90%) on test engines, and how does interval-based 3-way decision support compare against point-prediction policies with safety margins?
* **RQ3 (Evidence Grounding):** To what extent does RAG grounding eliminate unsupported or hallucinated maintenance directives compared to plain ungrounded LLM generations?
* **RQ4 (CAEMR Framework & Safety Gates):** Does the dual-gated CAEMR architecture (Conformal Decision Gate + Evidence Gate + Citation Validator) successfully prevent ungrounded claims when technical evidence is insufficient?

---

## 2. Architecture & Pipeline

```text
[ Turbofan Telemetry (C-MAPSS) ]
             │
             ▼
  [ Gradient Boosting Regressor ] ──► Point RUL Prediction (y_hat)
             │
             ▼
[ Conformal Uncertainty Model ] ──► 90% Prediction Interval [Low, High]
             │
             ▼
[ Conformal Decision Gate ] ──► 3-Way Policy: {MAINTAIN, INSPECT, CONTINUE}
             │
             ▼
[ Technical Corpus (NASA / TSOP) ] ──► nomic-embed-text Retrieval (Top-k Chunks)
             │
             ▼
     [ Evidence Gate ] ───────► Abstains if top similarity < 0.55
             │ (Passed)
             ▼
    [ Local LLM (Llama 3.2) ] ──► Generates Grounded Report with [Dxx] Tags
             │
             ▼
   [ Citation Validator ] ────► Verifies citation validity & numerical consistency
```

---

## 3. Directory Structure

```text
machinerul-ai/
├── data/
│   ├── raw/CMAPSSData/           # C-MAPSS FD001 data & NASA Saxena et al. paper
│   └── corpus/                   # Processed chunks & embedding index (embeddings.npy)
├── results/
│   ├── rq1_baselines.json        # RQ1 regression metrics & cap comparison
│   ├── rq2_conformal.json        # RQ2 coverage, widths & trade-off curves
│   └── rq3_rq4_evaluation.json   # RQ3/RQ4 ablation study results
├── rul.py                        # Data loading, feature extraction, causal rolling window
├── run_baselines.py              # RQ1: LR, RF, GBR models + cap search
├── run_conformal.py              # RQ2: Locally adaptive conformal intervals & 3-way decisions
├── build_corpus.py               # Corpus builder (PyMuPDF parser for PDF & TXT manuals)
├── retriever.py                  # nomic-embed-text vector embeddings & similarity search
├── caemr.py                      # CAEMR pipeline with Evidence Gate & Citation Validator
├── evaluate_rag.py               # RQ3/RQ4 evaluation across Plain LLM, RAG, and CAEMR
└── README.md
```

---

## 4. How to Run

### Setup Environment
```bash
# Uses Python 3.12/3.14 with local Ollama
source .venv/bin/activate
```

### Reproduce Experiments
```bash
# 1. Run RQ1 Baselines
python run_baselines.py

# 2. Run RQ2 Conformal Prediction & Decision Trade-offs
python run_conformal.py

# 3. Build Document Corpus & Embeddings
python build_corpus.py
python retriever.py

# 4. Generate Single Report with CAEMR
python caemr.py

# 5. Run Full RQ3 / RQ4 Ablation Study
python evaluate_rag.py

# 6. Predict RUL & Generate Report for Any New Machine
python predict.py --unit 34                        # Predict from fleet engine ID
python predict.py --file data/sample_new_engine.csv  # Predict from custom sensor CSV
python predict.py                                  # Interactive prompt mode
```

---

## 5. Summary of Findings

1. **RQ1:** GBR with validation-selected cap of 130 achieved Test RMSE of **18.8** and Test MAE of **13.9** (uncapped ground truth).
2. **RQ2:** Conformal prediction intervals achieved **91.0% empirical coverage** (target: 90%, 95% bootstrap CI: [85%, 96%]). The 3-way decision rule eliminated all missed critical maintenance events (0 missed out of 25 critical engines), with an honest trade-off analysis showing where constant safety margins are cost-competitive.
3. **RQ3 & RQ4:** Plain LLMs generated 0 verified citations. CAEMR achieved **100% citation precision** with zero hallucinated citation tags, and the evidence gate prevented ungrounded recommendations when technical documentation match was below confidence threshold.
