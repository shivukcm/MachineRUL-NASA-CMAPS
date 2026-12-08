import json
import os
import pickle
import sys
# pyrefly: ignore[missing-import]
import numpy as np
# pyrefly: ignore[missing-import]
import pandas as pd
# pyrefly: ignore[missing-import]
import plotly.express as px
# pyrefly: ignore[missing-import]
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

import caemr  # noqa: E402
import retriever  # noqa: E402
import rul  # noqa: E402
import ui_theme  # noqa: E402

BUNDLE_PATH = os.path.join(BASE_DIR, "data", "model_bundle.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SENSOR_NAMES = {
    "s2": "s2: LPC Outlet Temp (T24) [°R]",
    "s3": "s3: HPC Outlet Temp (T30) [°R]",
    "s4": "s4: LPT Outlet Temp (T50) [°R]",
    "s6": "s6: Bypass-Duct Pressure (P15) [psia]",
    "s7": "s7: HPC Outlet Total Pressure (P30) [psia]",
    "s8": "s8: Physical Fan Speed (Nf) [rpm]",
    "s9": "s9: Physical Core Speed (Nc) [rpm]",
    "s11": "s11: HPC Outlet Static Pressure (Ps30) [psia]",
    "s12": "s12: Fuel Flow to Ps30 Ratio (phi) [pps/psi]",
    "s13": "s13: Corrected Fan Speed (NRf) [rpm]",
    "s14": "s14: Corrected Core Speed (NRc) [rpm]",
    "s15": "s15: Bypass Ratio (BPR)",
    "s17": "s17: Bleed Enthalpy (htBleed)",
    "s20": "s20: HPT Coolant Bleed (W31) [lbm/s]",
    "s21": "s21: LPT Coolant Bleed (W32) [lbm/s]",
}


st.set_page_config(
    page_title="MachineRUL-AI | Prognostics & Decision Support",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ui_theme.inject_theme()


@st.cache_resource
def load_model_bundle():
    if not os.path.exists(BUNDLE_PATH):
        train_script = os.path.join(BASE_DIR, "train_and_save_model.py")
        # pyrefly: ignore[deprecated]
        os.system(f'"{sys.executable}" "{train_script}"')
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_cmapss():
    train, test, test_rul = rul.load_data()
    train = rul.add_rul(train)
    return train, test, test_rul


@st.cache_data
def compute_fleet_summary():
    bundle = load_model_bundle()
    _, test, test_rul = load_cmapss()
    model = bundle["model"]
    sigma_model = bundle["sigma_model"]
    q = bundle["q"]
    sensors = bundle["sensors"]
    H = bundle["H"]

    features = rul.make_features(test, sensors)
    is_last = (test.groupby("unit")["cycle"].transform("max") == test["cycle"]).to_numpy()
    last_features = features[is_last]
    last_raw = test[is_last].copy()

    preds = model.predict(last_features)
    sigmas = np.maximum(sigma_model.predict(last_features), 1.0)
    lows = np.maximum(preds - q * sigmas, 0.0)
    highs = preds + q * sigmas

    decisions = []
    for lo, hi in zip(lows, highs):
        if hi <= H:
            decisions.append("MAINTAIN")
        elif lo > H:
            decisions.append("CONTINUE")
        else:
            decisions.append("INSPECT")

    fleet_df = pd.DataFrame(
        {
            "Unit": last_raw["unit"].to_numpy(),
            "Current Cycle": last_raw["cycle"].to_numpy(),
            "Predicted RUL": np.round(preds, 1),
            "Lower 90%": np.round(lows, 1),
            "Upper 90%": np.round(highs, 1),
            "Interval Width": np.round(highs - lows, 1),
            "True RUL": np.round(test_rul, 1),
            "Covered": (test_rul >= lows) & (test_rul <= highs),
            "Decision": decisions,
        }
    )
    return fleet_df


def analyze_sensor_symptoms(latest_row, sensors):
    symptoms = []
    if "s3" in sensors and latest_row["s3"] > 1580:
        symptoms.append("elevated High-Pressure Compressor outlet temperature (T30)")
    if "s11" in sensors and latest_row["s11"] < 47.3:
        symptoms.append("reduced static pressure at High-Pressure Compressor outlet (Ps30)")
    if "s4" in sensors and latest_row["s4"] > 1400:
        symptoms.append("high Low-Pressure Turbine outlet temperature (T50)")
    if "s9" in sensors and latest_row["s9"] > 9070:
        symptoms.append("elevated core rotor speed (Nc)")
    if not symptoms:
        symptoms.append("stable baseline core speeds and nominal pressures")
    return ", ".join(symptoms)


def evaluate_engine_trajectory(engine_df):
    bundle = load_model_bundle()
    model = bundle["model"]
    sigma_model = bundle["sigma_model"]
    q = bundle["q"]
    sensors = bundle["sensors"]

    features = rul.make_features(engine_df, sensors)
    preds = model.predict(features)
    sigmas = np.maximum(sigma_model.predict(features), 1.0)
    lows = np.maximum(preds - q * sigmas, 0.0)
    highs = preds + q * sigmas

    traj = pd.DataFrame(
        {
            "Cycle": engine_df["cycle"].to_numpy(),
            "Predicted RUL": preds,
            "Lower Bound (90%)": lows,
            "Upper Bound (90%)": highs,
        }
    )
    return traj


# Sidebar Navigation
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">M</div>
            <div>
                <div class="brand-name">MachineRUL-AI</div>
                <div class="brand-kicker">Flight Intelligence Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-status">'
        '<div class="sidebar-status-row"><span><span class="live-dot"></span>Inference Core</span><strong>ONLINE</strong></div>'
        '<div class="sidebar-status-row"><span>Evidence Engine</span><strong>CAEMR</strong></div>'
        '<div class="sidebar-status-row"><span>Data Boundary</span><strong>LOCAL</strong></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Command Deck",
        [
            "🔍 Engine Diagnostics & CAEMR",
            "🛩️ Fleet Health Monitor (100 Engines)",
            "📊 Research Experiments (RQ1–RQ4)",
            "📚 Technical Manual Search (RAG)",
            "🎓 Student Guide",
        ],
    )

    st.divider()
    bundle = load_model_bundle()
    st.markdown("**Mission Configuration**")
    st.markdown(
        f"""
        <div class="sidebar-status">
            <div class="sidebar-status-row"><span>RUL Cap</span><strong>{bundle['CAP']} cycles</strong></div>
            <div class="sidebar-status-row"><span>Maintenance Horizon</span><strong>H = {bundle['H']}</strong></div>
            <div class="sidebar-status-row"><span>Conformal Quantile</span><strong>q = {bundle['q']:.2f}</strong></div>
            <div class="sidebar-status-row"><span>Active Sensors</span><strong>{len(bundle['sensors'])}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================================
# PAGE 1: ENGINE DIAGNOSTICS & CAEMR
# =====================================================================
if page == "🔍 Engine Diagnostics & CAEMR":
    ui_theme.page_header(
        "MISSION CONTROL / ENGINE DIAGNOSTICS",
        "Turbofan Engine Diagnostics",
        "Predict Remaining Useful Life, quantify uncertainty with conformal prediction, apply the "
        "three-way safety policy, and generate a citation-verified maintenance report.",
        "DIAGNOSTIC MODE",
    )

    _, test_df, test_rul = load_cmapss()
    fleet_df = compute_fleet_summary()

    col_src, col_sel, col_hor = st.columns([1.2, 1.8, 1.2])
    with col_src:
        source_mode = st.radio("Data Input Source", ["C-MAPSS Test Fleet", "Upload Custom Sensor CSV"], horizontal=True)

    custom_df = None
    selected_unit = 31
    true_rul_val = None

    if source_mode == "C-MAPSS Test Fleet":
        with col_sel:
            unit_options = [
                f"Unit {row['Unit']} — Cycle {row['Current Cycle']} | Pred RUL: {row['Predicted RUL']} ({row['Decision']})"
                for _, row in fleet_df.iterrows()
            ]
            default_idx = 30  # Unit 31
            chosen_label = st.selectbox("Select Engine Unit from Fleet (1–100):", unit_options, index=default_idx)
            selected_unit = int(chosen_label.split()[1])
        engine_df = test_df[test_df["unit"] == selected_unit].copy()
        true_rul_val = float(test_rul[selected_unit - 1])
    else:
        with col_sel:
            uploaded = st.file_uploader("Upload Engine Telemetry (.csv or .txt)", type=["csv", "txt"])
            use_sample = st.checkbox("Use built-in sample (`data/sample_new_engine.csv`)", value=True if not uploaded else False)
        if uploaded is not None:
            if uploaded.name.endswith(".csv"):
                engine_df = pd.read_csv(uploaded)
            else:
                engine_df = pd.read_csv(uploaded, sep=r"\s+", header=None, names=rul.columns)
            selected_unit = int(engine_df["unit"].iloc[-1]) if "unit" in engine_df.columns else 999
        elif use_sample:
            sample_path = os.path.join(BASE_DIR, "data", "sample_new_engine.csv")
            engine_df = pd.read_csv(sample_path)
            selected_unit = int(engine_df["unit"].iloc[-1]) if "unit" in engine_df.columns else 999
        else:
            st.info("Please upload a CSV file or check the sample box to proceed.")
            st.stop()

    with col_hor:
        H_custom = st.slider("Maintenance Horizon Threshold (H cycles)", min_value=10, max_value=60, value=int(bundle["H"]), step=5)

    # Calculate predictions
    traj_df = evaluate_engine_trajectory(engine_df)
    latest_traj = traj_df.iloc[-1]
    latest_raw = engine_df.iloc[-1]

    pred_rul = float(latest_traj["Predicted RUL"])
    low_b = float(latest_traj["Lower Bound (90%)"])
    high_b = float(latest_traj["Upper Bound (90%)"])
    current_cycle = int(latest_traj["Cycle"])

    if high_b <= H_custom:
        decision = "MAINTAIN"
        badge_class = "badge-maintain"
        decision_desc = "Upper 90% bound is ≤ Horizon. Immediate grounding / overhaul required."
    elif low_b > H_custom:
        decision = "CONTINUE"
        badge_class = "badge-continue"
        decision_desc = "Lower 90% bound is > Horizon. Safe for continued flight operations."
    else:
        decision = "INSPECT"
        badge_class = "badge-inspect"
        decision_desc = "Prediction interval crosses Horizon. Schedule borescope inspection."

    symptoms_str = analyze_sensor_symptoms(latest_raw, bundle["sensors"])

    st.divider()

    # Top KPI Metrics Row
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Engine Unit ID", f"Unit {selected_unit}", f"Cycle {current_cycle}")
    m2.metric("Point Predicted RUL", f"{pred_rul:.1f} cycles")
    m3.metric("90% Conformal Interval", f"[{low_b:.1f}, {high_b:.1f}]", f"±{(high_b - low_b)/2:.1f} cycles")
    if true_rul_val is not None:
        in_bounds = "✓ Inside Interval" if (low_b <= true_rul_val <= high_b) else "✗ Outside Interval"
        m4.metric("Ground Truth Test RUL", f"{true_rul_val:.0f} cycles", in_bounds)
    else:
        m4.metric("Ground Truth Test RUL", "Custom Upload", "Unlabeled")

    with m5:
        st.markdown("**Conformal Gate Decision**")
        st.markdown(f'<span class="decision-badge {badge_class}">● {decision}</span>', unsafe_allow_html=True)
        st.caption(decision_desc)

    st.markdown(
        f'<div class="telemetry-strip"><strong>Telemetry Signals</strong><span>{symptoms_str}</span></div>',
        unsafe_allow_html=True,
    )

    # Visual Charts Row
    c_left, c_right = st.columns(2)

    with c_left:
        ui_theme.section_label("Remaining Useful Life & 90% Uncertainty Fan")
        fig_rul = go.Figure()
        fig_rul.add_trace(
            go.Scatter(
                x=traj_df["Cycle"],
                y=traj_df["Upper Bound (90%)"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_rul.add_trace(
            go.Scatter(
                x=traj_df["Cycle"],
                y=traj_df["Lower Bound (90%)"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(59, 130, 246, 0.22)",
                name="90% Conformal Interval",
            )
        )
        fig_rul.add_trace(
            go.Scatter(
                x=traj_df["Cycle"],
                y=traj_df["Predicted RUL"],
                mode="lines",
                line=dict(color="#2563eb", width=3),
                name="Predicted RUL",
            )
        )
        fig_rul.add_hline(
            y=H_custom,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Maintenance Horizon (H={H_custom})",
            annotation_position="top left",
        )
        if true_rul_val is not None:
            fig_rul.add_trace(
                go.Scatter(
                    x=[current_cycle],
                    y=[true_rul_val],
                    mode="markers",
                    marker=dict(color="#10b981", size=12, symbol="star"),
                    name="True RUL (Last Cycle)",
                )
            )
        fig_rul.update_layout(
            xaxis_title="Operational Flight Cycle",
            yaxis_title="Remaining Useful Life (Cycles)",
            height=400,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(ui_theme.style_plotly_figure(fig_rul), use_container_width=True)

    with c_right:
        ui_theme.section_label("Sensor Telemetry Degradation Trends")
        available_sensors: list[str] = list(bundle["sensors"])
        default_sensors = ["s3", "s4", "s11", "s9"]
        sensor_labels: dict[str, str] = {}
        for sensor in available_sensors:
            label = SENSOR_NAMES.get(sensor)
            sensor_labels[label if label is not None else sensor] = sensor
        default_sensor_labels: list[str] = [
            label for label, sensor in sensor_labels.items() if sensor in default_sensors
        ]
        chosen_sensor_labels: list[str] = st.multiselect(
            "Select Sensors to Plot:",
            options=list(sensor_labels),
            default=default_sensor_labels,
        )
        chosen_sensors = [sensor_labels[label] for label in chosen_sensor_labels]
        if chosen_sensors:
            # Z-score normalize for multi-sensor overlay comparison or plot raw if single
            plot_df = engine_df[["cycle"] + chosen_sensors].copy()
            if len(chosen_sensors) > 1:
                for s in chosen_sensors:
                    std_val = plot_df[s].std()
                    if std_val > 1e-8:
                        plot_df[s] = (plot_df[s] - plot_df[s].mean()) / std_val
                y_label = "Normalized Sensor Value (Z-Score)"
            else:
                y_label = SENSOR_NAMES.get(chosen_sensors[0], chosen_sensors[0])

            fig_sens = go.Figure()
            for s in chosen_sensors:
                fig_sens.add_trace(
                    go.Scatter(
                        x=plot_df["cycle"],
                        y=plot_df[s],
                        mode="lines",
                        name=SENSOR_NAMES.get(s, s).split("[")[0].strip(), # pyright: ignore[reportOptionalMemberAccess]
                    )
                )
            fig_sens.update_layout(
                xaxis_title="Operational Flight Cycle",
                yaxis_title=y_label,
                height=335,
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(ui_theme.style_plotly_figure(fig_sens), use_container_width=True)

    st.divider()

    # CAEMR Report Generation Section
    ui_theme.section_label("CAEMR Evidence-Grounded Report Generation")
    r_col1, r_col2 = st.columns([1, 3])
    with r_col1:
        gen_mode = st.selectbox(
            "Select Reporting Mode:",
            ["caemr", "standard_rag", "plain_llm"],
            format_func=lambda m: {
                "caemr": "CAEMR (Dual-Gated + Verified Citations)",
                "standard_rag": "Standard RAG (Ungated Retrieval)",
                "plain_llm": "Plain LLM (No Documentation Grounding)",
            }[m],
        )
        run_btn = st.button("🚀 Generate Diagnostic Report (Llama 3.2)", type="primary", use_container_width=True)

        # Also preview retrieved chunks immediately without waiting for LLM
        query_preview = f"Turbofan engine sensor telemetry {symptoms_str} maintenance action RUL"
        retrieved_docs = retriever.retrieve(query_preview, top_k=2)
        st.markdown("**Retrieved Technical Evidence:**")
        for doc in retrieved_docs:
            st.markdown(f"- **`[{doc['id']}]`** ({doc['source']}) — Similarity: `{doc['score']:.3f}`")
            with st.expander(f"View [{doc['id']}] Excerpt"):
                st.write(doc["text"])

    with r_col2:
        if run_btn:
            with st.spinner(f"Querying local Ollama (llama3.2) in '{gen_mode}' mode..."):
                try:
                    res = caemr.generate_report(
                        unit_id=selected_unit,
                        cycle=current_cycle,
                        pred_rul=pred_rul,
                        low=low_b,
                        high=high_b,
                        decision=decision,
                        telemetry_summary=symptoms_str,
                        mode=gen_mode,
                    )
                    st.success("Report generated and citation validation completed.")
                    st.markdown(
                        f'<div class="report-card"><h3>Generated Engineering Maintenance Report</h3>{res["report"]}</div>',
                        unsafe_allow_html=True,
                    )

                    v_col1, v_col2, v_col3 = st.columns(3)
                    val_info = res["validation"]
                    v_col1.metric("Citation Validation", "✅ PASS" if val_info["valid"] else "❌ FAIL")
                    v_col2.metric("Verified Citations Used", ", ".join(val_info["citations_found"]) or "None")
                    v_col3.metric(
                        "Hallucinated Citations",
                        len(val_info["invalid_citations"]),
                        delta="0 invalid" if len(val_info["invalid_citations"]) == 0 else "Invalid tags detected!",
                    )
                except Exception as e:
                    st.error(f"Could not connect to local Ollama server (`localhost:11434`). Error: {e}")
        else:
            st.info("Click **'Generate Diagnostic Report (Llama 3.2)'** on the left to synthesize a live maintenance report grounded in the retrieved manuals.")


# =====================================================================
# PAGE 2: FLEET HEALTH MONITOR (100 ENGINES)
# =====================================================================
elif page == "🛩️ Fleet Health Monitor (100 Engines)":
    ui_theme.page_header(
        "MISSION CONTROL / FLEET HEALTH",
        "Active Fleet Health Overview",
        "Triage the NASA C-MAPSS test fleet using conformal uncertainty bounds and a safety-first "
        "three-way maintenance policy.",
        "100 ENGINES",
    )
    fleet_df = compute_fleet_summary()

    # pyrefly: ignore[unnecessary-type-conversion]
    n_maintain = int((fleet_df["Decision"] == "MAINTAIN").sum())
    # pyrefly: ignore[unnecessary-type-conversion]
    n_inspect = int((fleet_df["Decision"] == "INSPECT").sum())
    # pyrefly: ignore[unnecessary-type-conversion]
    n_continue = int((fleet_df["Decision"] == "CONTINUE").sum())
    empirical_cov = float(fleet_df["Covered"].mean() * 100)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🔴 Immediate Maintenance (MAINTAIN)", f"{n_maintain} Engines", "Upper 90% Bound ≤ 30")
    k2.metric("🟡 Manual Borescope Inspection (INSPECT)", f"{n_inspect} Engines", "Interval Crosses 30")
    k3.metric("🟢 Safe to Fly (CONTINUE)", f"{n_continue} Engines", "Lower 90% Bound > 30")
    k4.metric("🎯 Empirical Conformal Coverage", f"{empirical_cov:.1f}%", "Target: 90.0%")

    ui_theme.section_label("Fleet-Wide Conformal Intervals vs. Observed RUL")
    sorted_fleet = fleet_df.sort_values("Predicted RUL").reset_index(drop=True)
    sorted_fleet["Rank"] = sorted_fleet.index + 1

    color_map = {"MAINTAIN": "#FB7185", "INSPECT": "#FBBF24", "CONTINUE": "#34D399"}

    fig_fleet = go.Figure()
    for dec in ["MAINTAIN", "INSPECT", "CONTINUE"]:
        sub = sorted_fleet[sorted_fleet["Decision"] == dec]
        fig_fleet.add_trace(
            go.Scatter(
                x=sub["Rank"],
                y=sub["Predicted RUL"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=sub["Upper 90%"] - sub["Predicted RUL"],
                    arrayminus=sub["Predicted RUL"] - sub["Lower 90%"],
                    thickness=1.2,
                    width=3,
                ),
                mode="markers",
                name=f"Predicted ({dec})",
                marker=dict(color=color_map[dec], size=7),
                customdata=sub[["Unit", "Lower 90%", "Upper 90%", "True RUL"]],
                hovertemplate="<b>Unit %{customdata[0]}</b><br>Pred RUL: %{y:.1f}<br>90% Interval: [%{customdata[1]:.1f}, %{customdata[2]:.1f}]<br>True RUL: %{customdata[3]:.0f}<extra></extra>",
            )
        )

    fig_fleet.add_trace(
        go.Scatter(
            x=sorted_fleet["Rank"],
            y=sorted_fleet["True RUL"],
            mode="markers",
            name="True RUL",
            marker=dict(color="#1e293b", size=5, symbol="x"),
        )
    )
    fig_fleet.add_hline(y=30, line_dash="dash", line_color="#FB7185", annotation_text="Maintenance Horizon (H=30)")
    fig_fleet.update_layout(
        xaxis_title="Fleet Engines Sorted by Predicted RUL",
        yaxis_title="Remaining Useful Life (Cycles)",
        height=460,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(ui_theme.style_plotly_figure(fig_fleet), use_container_width=True)

    ui_theme.section_label("Filterable Fleet Triage Table")
    filter_dec = st.multiselect(
        "Filter by Maintenance Decision:",
        options=["MAINTAIN", "INSPECT", "CONTINUE"],
        default=["MAINTAIN", "INSPECT", "CONTINUE"],
    )
    st.dataframe(
        fleet_df[fleet_df["Decision"].isin(filter_dec)].sort_values("Predicted RUL"),
        use_container_width=True,
        hide_index=True,
    )


# =====================================================================
# PAGE 3: RESEARCH EXPERIMENTS (RQ1 - RQ4)
# =====================================================================
elif page == "📊 Research Experiments (RQ1–RQ4)":
    ui_theme.page_header(
        "RESEARCH OPERATIONS / EXPERIMENTS",
        "Experimental Benchmarks",
        "Explore the regression, conformal uncertainty, RAG grounding, and CAEMR safety-gate evidence "
        "behind every published project result.",
        "RQ1 — RQ4",
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "RQ1: Regression Models & RUL Capping",
            "RQ2: Conformal Intervals & Decision Safety",
            "RQ3 & RQ4: RAG Grounding & CAEMR Ablation",
        ]
    )

    with tab1:
        st.subheader("RQ1: Baseline Regressors & Piecewise-Linear Target Capping")
        rq1_path = os.path.join(RESULTS_DIR, "rq1_baselines.json")
        if os.path.exists(rq1_path):
            with open(rq1_path) as f:
                rq1 = json.load(f)

            rows = []
            cap_rows = []
            for model_name, data in rq1["results"].items():
                rows.append(
                    {
                        "Model": model_name,
                        "Optimal Cap": data["chosen_cap"],
                        "Test MAE (Uncapped)": round(data["test_vs_uncapped"]["MAE"], 2),
                        "Test RMSE (Uncapped)": round(data["test_vs_uncapped"]["RMSE"], 2),
                        "Test PHM Score": round(data["test_vs_uncapped"]["PHM"], 1),
                        "Test RMSE (vs Cap 125)": round(data["test_vs_capped125"]["RMSE"], 2),
                    }
                )
                for cap_k, rmse_v in data["val_rmse_by_cap"].items():
                    cap_rows.append({"Model": model_name, "RUL Cap": str(cap_k), "Validation RMSE": round(rmse_v, 2)})

            c1, c2 = st.columns([1.2, 1.5])
            with c1:
                st.markdown("**Test Set Performance Summary**")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                st.success(
                    "**Finding:** Gradient Boosting Regressor (GBR) with a validation-selected cap of **130 cycles** "
                    "achieves the lowest error (**MAE = 13.89**, **RMSE = 18.83**, **PHM = 692.5**)."
                )
            with c2:
                fig_cap = px.line(
                    pd.DataFrame(cap_rows),
                    x="RUL Cap",
                    y="Validation RMSE",
                    color="Model",
                    markers=True,
                    title="Effect of Piecewise-Linear RUL Cap on Engine-Grouped Validation RMSE",
                )
                st.plotly_chart(ui_theme.style_plotly_figure(fig_cap), use_container_width=True)

    with tab2:
        st.subheader("RQ2: Locally Adaptive Conformal Coverage & 3-Way Decision Policy")
        rq2_path = os.path.join(RESULTS_DIR, "rq2_conformal.json")
        if os.path.exists(rq2_path):
            with open(rq2_path) as f:
                rq2 = json.load(f)

            k1, k2, k3 = st.columns(3)
            k1.metric("Empirical Test Coverage", f"{rq2['coverage']['value']*100:.1f}%", "Nominal Target: 90.0%")
            k2.metric("95% Bootstrap CI", f"[{rq2['coverage']['ci95'][0]*100:.0f}%, {rq2['coverage']['ci95'][1]*100:.0f}%]")
            k3.metric("Mean Interval Width", f"{rq2['mean_width']:.1f} cycles")

            pol_rows = []
            for p_name, p_data in rq2["policies"].items():
                pol_rows.append(
                    {
                        "Decision Policy": p_name,
                        "Missed Failures (%)": round(p_data["rates"]["missed"] * 100, 1),
                        "Unnecessary Maintenance (%)": round(p_data["rates"]["unnecessary"] * 100, 1),
                        "Manual Inspection Rate (%)": round(p_data["rates"]["inspect"] * 100, 1),
                    }
                )
            pol_df = pd.DataFrame(pol_rows)
            st.dataframe(pol_df, use_container_width=True, hide_index=True)

            fig_pol = px.bar(
                pol_df.melt(id_vars="Decision Policy", var_name="Metric", value_name="Percentage (%)"),
                x="Decision Policy",
                y="Percentage (%)",
                color="Metric",
                barmode="group",
                title="Comparison of Maintenance Decision Policies (H = 30 cycles)",
            )
            st.plotly_chart(ui_theme.style_plotly_figure(fig_pol), use_container_width=True)

    with tab3:
        st.subheader("RQ3 & RQ4: Grounding & Safety Gate Ablation Study")
        rq3_path = os.path.join(RESULTS_DIR, "rq3_rq4_evaluation.json")
        if os.path.exists(rq3_path):
            with open(rq3_path) as f:
                rq3 = json.load(f)

            sum_rows = []
            for mode_k, m_data in rq3["summary"].items():
                sum_rows.append(
                    {
                        "Mode": mode_k.upper(),
                        "Total Citations": m_data["total_citations"],
                        "Valid Citations": m_data["valid_citations"],
                        "Hallucinated Citations": m_data["hallucinated_citations"],
                        "Citation Precision (%)": m_data["citation_precision_pct"],
                        "Grounded Reports (%)": m_data["grounded_reports_pct"],
                        "Numerical Faithfulness (%)": m_data["numerical_faithfulness_pct"],
                    }
                )
            st.dataframe(pd.DataFrame(sum_rows), use_container_width=True, hide_index=True)

            st.markdown("#### Sample Per-Engine Ablation Outputs")
            mode_pick = st.radio("View Reports From Mode:", ["caemr", "standard_rag", "plain_llm"], horizontal=True)
            st.dataframe(pd.DataFrame(rq3["per_engine"][mode_pick]), use_container_width=True, hide_index=True)


# =====================================================================
# PAGE 4: TECHNICAL MANUAL SEARCH (RAG)
# =====================================================================
elif page == "📚 Technical Manual Search (RAG)":
    ui_theme.page_header(
        "KNOWLEDGE BASE / EVIDENCE RETRIEVAL",
        "Technical Manual & NASA Corpus Explorer",
        "Search FAA, NASA, C-MAPSS, and turbofan technical evidence through hybrid dense + BM25 "
        "retrieval with reciprocal-rank fusion, MMR diversity, and evidence-gate visibility.",
        "1,183 CHUNKS",
    )

    query_str = st.text_input(
        "Enter Technical Query or Sensor Symptom:",
        value="High pressure compressor outlet temperature T30 blade tip clearance borescope inspection",
    )
    top_k = st.slider("Number of Chunks to Retrieve (top_k):", 1, 10, 4)

    if query_str:
        try:
            hits = retriever.retrieve(query_str, top_k=top_k)
            for h in hits:
                passes_gate = h["score"] >= caemr.EVIDENCE_THRESHOLD
                gate_status = (
                    '<span class="gate-pill gate-pass">● EVIDENCE VERIFIED</span>'
                    if passes_gate
                    else '<span class="gate-pill gate-low">● LOW CONFIDENCE</span>'
                )
                st.markdown(
                    f"""
                    <div class="evidence-card">
                        <div class="evidence-head">
                            <span>[{h['id']}] · {h['source']} · Page {h['page']}</span>
                            {gate_status}
                        </div>
                        <div class="evidence-source">SIMILARITY {h['score']:.3f} · {h.get('doc_type', 'technical document').replace('_', ' ').upper()}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.write(h["text"])
        except Exception as e:
            st.error(f"Error querying embeddings via local Ollama (`nomic-embed-text`): {e}")


# =====================================================================
# PAGE 5: STUDENT GUIDE
# =====================================================================
elif page == "🎓 Student Guide":
    guide_path = os.path.join(BASE_DIR, "README_STUDENT_GUIDE.md")
    if os.path.exists(guide_path):
        with open(guide_path, "r") as f:
            st.markdown(f.read())
    else:
        st.warning("Student guide file not found.")

