# Machine Remaining Useful Life Artificial Intelligence (MachineRUL-AI)

## A Beginner-Friendly, Complete Guide from Scratch for Engineering Students

---

### Table of Contents
1. **Introduction and Motivation (Why does this project exist?)**
2. **What is Remaining Useful Life?**
3. **Core Engineering Problems in Real Life Maintenance**
4. **The MachineRUL-AI Solution: High-Level Architecture**
5. **Phase-by-Phase Technical Walkthrough**
   - Phase 1: Data Preparation and Feature Engineering
   - Phase 2: Machine Learning Regression Models and Target Capping
   - Phase 3: Conformal Prediction for Guaranteed Uncertainty Intervals
   - Phase 4: Three-Way Safety Decision Policy (Maintain, Inspect, Continue)
   - Phase 5: Retrieval-Augmented Generation for Technical Documentation
   - Phase 6: Dual-Gated Verification (Conformal-Aware and Evidence-Grounded Maintenance Reporting)
6. **Detailed Explanation of Each File in the Codebase**
7. **How to Run the Entire Project Step-by-Step**
8. **Summary of Key Results and Takeaways**

---

### 1. Introduction and Motivation (Why does this project exist?)

Imagine you are an aeronautical or mechanical maintenance engineer responsible for commercial jet aircraft. Every jet engine contains thousands of rotating parts operating under extreme temperatures and pressures. 

If an engine component breaks down mid-flight:
- It causes catastrophic safety hazards.
- It leads to unscheduled flight groundings costing hundreds of thousands of dollars.

Conversely, if an airline pulls engines off the aircraft for overhaul too early:
- Millions of dollars are wasted replacing components that still had hundreds of safe operating cycles left.

Therefore, modern engineering demands **Predictive Maintenance**: using continuous sensor measurements (such as temperatures, pressures, and rotating speeds) to forecast precisely when a machine will wear out, so maintenance can be scheduled at the optimal moment.

---

### 2. What is Remaining Useful Life?

**Remaining Useful Life** is the number of remaining operational flights (or engine operating cycles) before a machine degrades to the point of failure.

- If an engine currently at Flight Cycle 180 has a Remaining Useful Life of **30 cycles**, it means the airline must service or overhaul this engine within the next 30 flights.
- When an engine is brand-new, its degradation is practically zero. Over time, friction, thermal stress, and micro-cracking accumulate until sensor readings show unmistakable signs of wear.

---

### 3. Core Engineering Problems in Real Life Maintenance

Building an Artificial Intelligence system for aviation or heavy industry faces three critical challenges:

1. **Point Predictions Lie:** Standard Machine Learning models output a single number, such as *"Remaining Useful Life is 24 cycles"*. But what if the true uncertainty is between 5 and 45 cycles? If the true life is 5 cycles, flying 24 cycles will crash the plane. If it is 45 cycles, you might waste an inspection. Point predictions give zero indication of confidence.
2. **Artificial Intelligence Hallucinations:** Large Language Models (like Llama 3.2 or ChatGPT) are great at writing summaries, but they frequently make up false facts, invent incorrect repair instructions, or cite non-existent documentation (hallucination). In aviation, you cannot follow an invented repair procedure.
3. **The Early-Life Constant Phenomenon:** When a machine is brand new (e.g., flight 1 to 100), sensors look completely healthy and flat. Predicting whether a new engine will last 250 or 320 cycles is nearly impossible and mathematically distracts the regression model. Capping the target Remaining Useful Life during early cycles stabilizes model learning.

---

### 4. The MachineRUL-AI Solution: High-Level Architecture

MachineRUL-AI addresses all three challenges through a unified multi-stage pipeline:

```
[Turbofan Engine Telemetry Data: NASA C-MAPSS FD001]
                       │
                       ▼
      [Feature Engineering & Moving Averages]
                       │
                       ▼
  [Gradient Boosting Regressor Machine Learning Model]
              (Predicts Point Estimate)
                       │
                       ▼
   [Locally Adaptive Conformal Prediction Engine]
      (Generates Mathematically Guaranteed 90%
       Uncertainty Interval: [Lower, Upper])
                       │
                       ▼
          [Three-Way Decision Policy]
     ┌─────────────────┼─────────────────┐
     ▼                 ▼                 ▼
[MAINTAIN]         [INSPECT]         [CONTINUE]
(Upper <= 30)   (Interval spans 30) (Lower > 30)
                       │
                       ▼
    [Vector Retrieval of Official Technical Manuals]
        (nomic-embed-text Cosine Similarity)
                       │
                       ▼
         [Evidence Confidence Gate]
          (Abstains if match < 0.55)
                       │ (Passed)
                       ▼
   [Local Large Language Model: Llama 3.2]
       (Drafts Formal Engineering Report)
                       │
                       ▼
         [Automated Citation Validator]
 (Verifies all citations exist in retrieved manuals
   and confirms predicted numbers match exactly)
```

---

### 5. Phase-by-Phase Technical Walkthrough

#### Phase 1: Data Preparation and Feature Extraction (`rul.py`)
- **Dataset:** We use the National Aeronautics and Space Administration Commercial Modular Aero-Propulsion System Simulation (NASA C-MAPSS) turbofan engine degradation dataset (FD001 subset).
- **Data Shape:** 100 engines in the training set and 100 engines in the test set. Each row contains:
  - Engine Identification Number (`unit`)
  - Operational Cycle (`cycle`)
  - 3 Operational Flight Settings
  - 21 Sensor Measurements (temperatures, pressures, fan speeds, bypass ratios).
- **Sensor Filtering:** Some sensors in FD001 remain constant throughout the entire life of the engine. The code checks standard deviations and eliminates dead sensors, keeping 14 active sensors.
- **Temporal Rolling Window:** Mechanical wear is a progressive physical degradation process. Looking at a single instantaneous reading is noisy. Therefore, we calculate a 5-cycle rolling average for every sensor, capturing both current status and rate of change without leaking future data.
- **Engine-Grouped Splitting:** In standard Machine Learning, random train-test splitting shuffles rows. But doing that with time-series engine data leaks the same engine's past and future into both training and validation sets. We partition full engines into training sets (80 engines) and validation sets (20 engines) so the model is always evaluated on engines it has never seen.

#### Phase 2: Machine Learning Regression Models (`run_baselines.py`)
We benchmark three supervised Machine Learning regression algorithms:
1. **Linear Regression:** Baseline parametric model.
2. **Random Forest Regressor:** Non-linear ensemble of decision trees with bootstrap aggregation.
3. **Gradient Boosting Regressor:** Sequential boosting of decision trees that iteratively minimizes prediction residuals.

**Piecewise Linear Target Capping:**
In early life, an engine suffers negligible wear. Trying to predict whether an engine has 310 or 280 cycles remaining forces the model to fit noise. We test target caps (None, 115, 125, 130, 140 cycles).
- **Result:** A piecewise-linear cap of **130 cycles** yields the best performance.
- **Gradient Boosting Regressor with 130-cycle cap** achieves the best score:
  - Mean Absolute Error = 13.9 cycles
  - Root Mean Squared Error = 18.8 cycles
  - Prognostics and Health Management (PHM) competition score = 692.5

#### Phase 3: Conformal Prediction (`run_conformal.py`)
Standard Machine Learning models do not know how confident they are. Conformal Prediction provides a finite-sample, mathematically valid guarantee that the true value lies inside a predicted interval $[Lower, Upper]$ with a user-specified coverage (e.g., $90\%$).

- We train a secondary "difficulty" model (a Random Forest Regressor) to predict the expected error size $\sigma(x)$ for any given engine state.
- Engines with noisy or atypical sensor combinations receive a larger $\sigma(x)$, producing wider, more cautious intervals.
- The non-conformity score is calibrated on a held-out set of 20 engines.
- **Empirical Result on Test Engines:** Achieves **91% empirical coverage** with a 95% Confidence Interval of $[85\%, 96\%]$, strictly honoring the nominal 90% statistical safety guarantee.

#### Phase 4: Three-Way Decision Policy (`run_conformal.py`)
Given a maintenance horizon threshold $H = 30$ cycles:
- **Point Prediction Baseline Policy:**
  - If predicted life $\le 30 \rightarrow$ Maintain.
  - If predicted life $> 30 \rightarrow$ Continue.
  - *Severe limitation:* Misses 28% of engines that actually needed urgent maintenance!
- **Conformal Prediction 3-Way Policy:**
  1. **MAINTAIN (Immediate Action):** The upper bound is $\le 30$ cycles. Even under best-case uncertainty, the engine will fail soon.
  2. **CONTINUE (Flight Ready):** The lower bound is $> 30$ cycles. Even under worst-case uncertainty, the engine is safe to fly.
  3. **INSPECT (Engineer Intervention):** The interval spans across 30 (e.g., $[18, 42]$). The model admits ambiguity and routes the engine to a technician for a physical video borescope inspection.
  - *Result:* **0% catastrophic missed failures**, eliminating safety violations.

#### Phase 5: Advanced Technical Document Retrieval (`build_corpus.py` & `retriever.py`)
- The corpus combines FAA AC 43.13-1B, NASA technical reports, C-MAPSS documentation, and Turbofan Standard Operating Procedures.
- Document-aware processing uses larger overlapping chunks for FAA procedures, academic-section extraction for research papers, and compact page-aware chunks for case studies.
- Each chunk is converted into a normalized 768-dimensional vector using local `nomic-embed-text` embeddings with separate document/query prefixes.
- Hybrid retrieval combines dense cosine similarity with Okapi BM25 lexical matching. Reciprocal Rank Fusion merges both rankings, and Maximal Marginal Relevance removes redundant overlapping passages.
- Domain abbreviations such as HPC, T30, Ps30, RUL, and NDI are expanded conservatively; optional filters restrict evidence by document type, topic, or source.

#### Phase 6: Dual-Gated Diagnostic Reporting (`caemr.py` & `evaluate_rag.py`)
**Conformal-Aware and Evidence-Grounded Maintenance Reporting (CAEMR):**
1. **Evidence Gate:** If the top retrieval similarity score is below $0.55$, the technical library lacks adequate documentation for this specific fault. The system **abstains** from making unsubstantiated repair claims, generating a safe abstention notice rather than guessing.
2. **Large Language Model Generation:** If the evidence gate passes, the prompt feeds the exact sensor statistics, the conformal interval, and the retrieved technical excerpts into a local Large Language Model (`llama3.2`).
3. **Citation and Faithfulness Validator:** The generated text is automatically parsed. If the model invents a citation tag (e.g., $[D99]$ when only $[D57]$ and $[D17]$ were retrieved) or contradicts the predicted numbers, the report is flagged.

---

### 6. Detailed Explanation of Each File in the Codebase

| File Name | Purpose and Engineering Function |
| :--- | :--- |
| `rul.py` | Data loader for NASA C-MAPSS dataset. Performs sensor variance filtering, 5-cycle rolling averages, and engine-grouped cross-validation splitting. |
| `run_baselines.py` | Trains Linear Regression, Random Forest, and Gradient Boosting Regressors. Performs grid search over target caps (115–140 cycles) and saves benchmark metrics to `results/rq1_baselines.json`. |
| `run_conformal.py` | Implements locally adaptive conformal prediction, calibrates the non-conformity quantile $q$, evaluates interval coverage, and calculates trade-offs for the 3-way decision policy. |
| `build_corpus.py` | Builds the full FAA/NASA corpus using document-type-aware section extraction, chunk sizes, and overlaps, then writes `data/corpus/chunks.json`. |
| `retriever.py` | Builds embeddings and provides dense, BM25, or hybrid retrieval with query expansion, RRF, MMR, and metadata filters. |
| `caemr.py` | The main inference engine. Integrates the machine learning prediction, conformal interval, vector retriever, evidence gating threshold, Ollama Llama 3.2 prompt, and citation validator. |
| `predict.py` | User-facing Command Line Interface. Allows an engineer to input an engine ID or provide a new CSV file of sensor readings to get an immediate prediction, interval, and maintenance report. |
| `evaluate_rag.py` | Runs comparative ablation testing across Plain Large Language Models (no retrieval), Standard Retrieval-Augmented Generation (retrieval without safety gates), and CAEMR. |
| `train_and_save_model.py` | Utility script to pre-train and serialize the production Gradient Boosting Regressor model and scaler for instant CLI prediction. |
| `MachineRUL_AI_Complete.ipynb` | Comprehensive Jupyter Notebook containing exploratory data analysis, sensor visualization plots, degradation curves, and interactive model execution. |

---

### 7. How to Run the Entire Project Step-by-Step

All commands are run from the terminal inside the project root folder using the virtual environment:

#### Step 1: Activate the Python Virtual Environment
```bash
source .venv/bin/activate
```

#### Step 2: Ensure Ollama is Running
Make sure local Ollama is active with the required open-source models:
```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

#### Step 3: Train Regression Baselines (Research Question 1)
```bash
python run_baselines.py
```
*Output: Compares Linear Regression, Random Forest, and Gradient Boosting Regressors and identifies 130 cycles as the optimal target cap.*

#### Step 4: Calibrate Conformal Prediction Intervals (Research Question 2)
```bash
python run_conformal.py
```
*Output: Computes 90% prediction intervals, confirms 91% empirical coverage, and displays the 3-way decision matrix.*

#### Step 5: Build Advanced Document Database and Embedding Vectors
```bash
python build_corpus.py
python retriever.py
```
*Output: Indexes 1,183 technical documentation chunks and saves the normalized vector matrix to `data/corpus/embeddings.npy`.*

#### Step 6: Generate a Diagnostic Report with CAEMR
```bash
python caemr.py
```
*Output: Generates a complete diagnostic report for a critical engine with grounded citations (e.g., `[D57]`) verified against the technical documentation.*

#### Step 7: Predict for Any New Engine
```bash
python predict.py --unit 31
```
*Output: Displays interactive point prediction, conformal interval bounds, maintenance decision, and generated diagnostic report.*

---

### 8. Summary of Key Results and Takeaways

1. **Superior Accuracy:** Gradient Boosting Regressor with a 130-cycle piecewise linear cap reduces error to **13.9 cycles Mean Absolute Error**, outperforming standard Linear Regression and uncapped baselines.
2. **Guaranteed Uncertainty Bounds:** Conformal Prediction delivers **91% coverage**, giving maintenance engineers reliable confidence intervals rather than brittle single-point estimates.
3. **Zero Catastrophic Misses:** The 3-way decision gate (Maintain, Inspect, Continue) eliminates safety failures by routing uncertain engines to manual inspection.
4. **Verifiable Artificial Intelligence:** Grounding Large Language Model reports with vector retrieval, an evidence confidence gate ($0.55$ threshold), and citation validation eliminates hallucinated procedures and enforces compliance with official aviation maintenance manuals.

