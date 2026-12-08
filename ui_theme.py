"""Shared visual system for the MachineRUL-AI Streamlit application."""
from __future__ import annotations

import streamlit as st

COLORS = {
    "bg": "#07111F",
    "panel": "#0D1B2A",
    "panel_alt": "#10233A",
    "border": "#1E3A52",
    "text": "#E6F0F8",
    "muted": "#8FA9BF",
    "cyan": "#38BDF8",
    "cyan_soft": "rgba(56, 189, 248, 0.14)",
    "green": "#34D399",
    "amber": "#FBBF24",
    "red": "#FB7185",
    "purple": "#A78BFA",
    "navy": "#0A1626",
}

THEME_CSS = """
<style>
:root {
    --mr-bg: #07111F;
    --mr-panel: #0D1B2A;
    --mr-panel-alt: #10233A;
    --mr-border: #1E3A52;
    --mr-border-bright: #2B5878;
    --mr-text: #E6F0F8;
    --mr-muted: #8FA9BF;
    --mr-cyan: #38BDF8;
    --mr-green: #34D399;
    --mr-amber: #FBBF24;
    --mr-red: #FB7185;
    --mr-purple: #A78BFA;
    --mr-shadow: 0 18px 45px rgba(0, 0, 0, 0.24);
}

.stApp {
    color: var(--mr-text);
    background:
        radial-gradient(circle at 83% 3%, rgba(56, 189, 248, 0.11), transparent 28rem),
        radial-gradient(circle at 18% 100%, rgba(167, 139, 250, 0.07), transparent 32rem),
        linear-gradient(180deg, #07111F 0%, #081523 48%, #07111F 100%);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    opacity: 0.16;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.06) 1px, transparent 1px);
    background-size: 42px 42px;
    mask-image: linear-gradient(to bottom, black, transparent 82%);
}

.block-container {
    max-width: 1480px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1.25rem;
}

[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 15% 0%, rgba(56, 189, 248, 0.14), transparent 18rem),
        linear-gradient(180deg, #081523 0%, #07111F 100%);
    border-right: 1px solid var(--mr-border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.2rem;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--mr-muted);
}

.brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    padding: 0.25rem 0 0.9rem;
}

.brand-mark {
    width: 46px;
    height: 46px;
    display: grid;
    place-items: center;
    border-radius: 14px;
    color: #06121F;
    font-size: 1.45rem;
    font-weight: 900;
    background: linear-gradient(135deg, #7DD3FC 0%, #38BDF8 48%, #22D3EE 100%);
    box-shadow: 0 10px 30px rgba(56, 189, 248, 0.26);
}

.brand-name {
    color: var(--mr-text);
    font-size: 1.28rem;
    font-weight: 780;
    letter-spacing: -0.02em;
    line-height: 1.05;
}

.brand-kicker {
    margin-top: 0.25rem;
    color: var(--mr-cyan);
    font-size: 0.68rem;
    font-weight: 750;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}

.sidebar-status {
    margin: 0.25rem 0 0.9rem;
    padding: 0.8rem 0.9rem;
    border: 1px solid var(--mr-border);
    border-radius: 14px;
    background: rgba(13, 27, 42, 0.78);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
}

.sidebar-status-row {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    color: var(--mr-muted);
    font-size: 0.75rem;
    padding: 0.18rem 0;
}

.sidebar-status-row strong {
    color: var(--mr-text);
    font-weight: 650;
}

.live-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    margin-right: 0.38rem;
    border-radius: 50%;
    background: var(--mr-green);
    box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.10), 0 0 12px rgba(52, 211, 153, 0.45);
}

.page-hero {
    position: relative;
    overflow: hidden;
    margin: 0 0 1.15rem;
    padding: 1.35rem 1.5rem;
    border: 1px solid var(--mr-border);
    border-radius: 20px;
    background:
        linear-gradient(110deg, rgba(13, 27, 42, 0.96) 0%, rgba(16, 35, 58, 0.93) 64%, rgba(56, 189, 248, 0.08) 100%);
    box-shadow: var(--mr-shadow);
}

.page-hero::after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    right: -115px;
    top: -170px;
    border: 1px solid rgba(56, 189, 248, 0.24);
    border-radius: 50%;
    box-shadow: 0 0 0 34px rgba(56, 189, 248, 0.025), 0 0 0 68px rgba(56, 189, 248, 0.018);
}

.hero-eyebrow {
    color: var(--mr-cyan);
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}

.hero-title {
    color: var(--mr-text);
    font-size: clamp(1.65rem, 3vw, 2.35rem);
    font-weight: 780;
    letter-spacing: -0.035em;
    line-height: 1.12;
    margin: 0;
}

.hero-copy {
    max-width: 900px;
    margin-top: 0.55rem;
    color: #ABC0D1;
    font-size: 0.94rem;
    line-height: 1.6;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    margin-left: 0.7rem;
    padding: 0.3rem 0.6rem;
    vertical-align: middle;
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 999px;
    color: #BAE6FD;
    background: rgba(56, 189, 248, 0.08);
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}

.section-label {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin: 0.65rem 0 0.8rem;
    color: var(--mr-text);
    font-size: 0.82rem;
    font-weight: 750;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.section-label::before {
    content: "";
    width: 4px;
    height: 18px;
    border-radius: 999px;
    background: linear-gradient(180deg, var(--mr-cyan), #22D3EE);
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.35);
}

[data-testid="stMetric"] {
    position: relative;
    overflow: hidden;
    min-height: 116px;
    padding: 1rem 1.05rem 0.9rem;
    border: 1px solid var(--mr-border);
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(16, 35, 58, 0.94), rgba(10, 22, 38, 0.94));
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.16);
}

[data-testid="stMetric"]::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--mr-cyan), transparent 85%);
}

[data-testid="stMetricLabel"] p {
    color: var(--mr-muted) !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.045em;
    text-transform: uppercase;
}

[data-testid="stMetricValue"] {
    color: var(--mr-text) !important;
    font-size: 1.62rem !important;
    font-weight: 760 !important;
    letter-spacing: -0.03em;
}

[data-testid="stMetricDelta"] {
    color: var(--mr-muted) !important;
}

.stButton > button,
.stDownloadButton > button {
    min-height: 42px;
    border: 1px solid var(--mr-border-bright);
    border-radius: 12px;
    color: var(--mr-text);
    background: linear-gradient(180deg, #132940, #0D1B2A);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.14);
    font-weight: 700;
    transition: transform 150ms ease, border-color 150ms ease, box-shadow 150ms ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    border-color: var(--mr-cyan);
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.2), 0 0 0 1px rgba(56, 189, 248, 0.12);
}

.stButton > button[kind="primary"] {
    color: #04111D;
    border: 0;
    background: linear-gradient(135deg, #7DD3FC, #38BDF8 55%, #22D3EE);
    box-shadow: 0 12px 30px rgba(56, 189, 248, 0.22);
}

[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    min-height: 42px;
    border: 1px solid var(--mr-border);
    border-radius: 12px;
    color: var(--mr-text);
    background: rgba(7, 17, 31, 0.72);
}

[data-testid="stTextInput"] input:focus,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
    border-color: var(--mr-cyan);
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.10);
}

[data-baseweb="select"] > div,
[data-baseweb="popover"] > div {
    background: var(--mr-panel-alt) !important;
}

[data-testid="stWidgetLabel"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {
    color: #C8D8E5 !important;
    font-size: 0.78rem !important;
    font-weight: 650 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 0.34rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    min-height: 42px;
    padding: 0.56rem 0.7rem;
    border: 1px solid transparent;
    border-radius: 11px;
    color: #AFC3D3;
    background: rgba(255, 255, 255, 0.025);
    transition: all 150ms ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    color: var(--mr-text);
    background: rgba(56, 189, 248, 0.06);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    color: #E6F0F8;
    border-color: rgba(56, 189, 248, 0.30);
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.15), rgba(56, 189, 248, 0.045));
    box-shadow: inset 3px 0 0 var(--mr-cyan);
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: 0.82rem;
    font-weight: 640;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    padding: 0.3rem;
    border: 1px solid var(--mr-border);
    border-radius: 14px;
    background: rgba(7, 17, 31, 0.62);
}

.stTabs [data-baseweb="tab"] {
    min-height: 42px;
    border-radius: 10px;
    color: var(--mr-muted);
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    color: #E6F0F8 !important;
    background: linear-gradient(180deg, #17304A, #10233A) !important;
    box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.22);
}

[data-testid="stExpander"] {
    overflow: hidden;
    border: 1px solid var(--mr-border);
    border-radius: 14px;
    background: rgba(13, 27, 42, 0.72);
}

[data-testid="stExpander"] summary {
    color: #C9DAE7;
    font-weight: 650;
}

[data-testid="stDataFrame"] {
    overflow: hidden;
    border: 1px solid var(--mr-border);
    border-radius: 14px;
    background: rgba(13, 27, 42, 0.72);
}

.stAlert {
    border: 1px solid var(--mr-border);
    border-radius: 14px;
    background: rgba(13, 27, 42, 0.90);
}

.stAlert [data-testid="stMarkdownContainer"] p {
    color: #C8D8E5;
}

hr {
    margin: 1.35rem 0;
    border-color: var(--mr-border);
}

.decision-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    margin-top: 0.25rem;
    padding: 0.48rem 0.72rem;
    border: 1px solid;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.05em;
}

.badge-maintain {
    color: #FDA4AF;
    border-color: rgba(251, 113, 133, 0.35);
    background: rgba(251, 113, 133, 0.10);
    box-shadow: 0 0 22px rgba(251, 113, 133, 0.08);
}

.badge-inspect {
    color: #FCD34D;
    border-color: rgba(251, 191, 36, 0.35);
    background: rgba(251, 191, 36, 0.10);
    box-shadow: 0 0 22px rgba(251, 191, 36, 0.08);
}

.badge-continue {
    color: #6EE7B7;
    border-color: rgba(52, 211, 153, 0.35);
    background: rgba(52, 211, 153, 0.10);
    box-shadow: 0 0 22px rgba(52, 211, 153, 0.08);
}

.telemetry-strip {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin: 0.2rem 0 0.8rem;
    padding: 0.78rem 0.95rem;
    border: 1px solid rgba(56, 189, 248, 0.20);
    border-radius: 14px;
    color: #C9DAE7;
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.09), rgba(56, 189, 248, 0.025));
}

.telemetry-strip strong {
    color: var(--mr-cyan);
    font-size: 0.74rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

.st-key-report-card {
    padding: 1.15rem 1.25rem;
    border: 1px solid var(--mr-border);
    border-left: 3px solid var(--mr-cyan);
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(16, 35, 58, 0.95), rgba(10, 22, 38, 0.95));
    box-shadow: var(--mr-shadow);
}

.st-key-report-card h3 {
    color: var(--mr-text);
    margin-top: 0;
}

.st-key-report-card p, .st-key-report-card li {
    color: #C8D8E5;
    line-height: 1.65;
}

.evidence-card {
    padding: 0.9rem 1rem;
    border: 1px solid var(--mr-border);
    border-radius: 14px;
    background: rgba(13, 27, 42, 0.82);
}

.evidence-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    color: var(--mr-text);
    font-weight: 700;
}

.evidence-source {
    color: var(--mr-cyan);
    font-size: 0.74rem;
    font-weight: 750;
    letter-spacing: 0.04em;
}

.gate-pill {
    display: inline-block;
    padding: 0.22rem 0.48rem;
    border-radius: 999px;
    font-size: 0.67rem;
    font-weight: 750;
}

.gate-pass {
    color: #6EE7B7;
    background: rgba(52, 211, 153, 0.11);
}

.gate-low {
    color: #FDA4AF;
    background: rgba(251, 113, 133, 0.11);
}

@media (max-width: 800px) {
    .block-container { padding: 1rem 1rem 3rem; }
    .page-hero { padding: 1.1rem; border-radius: 16px; }
    .hero-title { font-size: 1.65rem; }
}
</style>
"""


def inject_theme() -> None:
    """Inject the shared MachineRUL-AI design system."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, description: str, tag: str = "SYSTEM ONLINE") -> None:
    """Render the consistent page title treatment."""
    st.markdown(
        f"""
        <section class="page-hero">
            <div class="hero-eyebrow">{eyebrow}</div>
            <h1 class="hero-title">{title}<span class="hero-tag">● {tag}</span></h1>
            <div class="hero-copy">{description}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def section_label(label: str) -> None:
    """Render a compact, consistently styled section label."""
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def style_plotly_figure(figure):
    """Apply the shared chart treatment to a Plotly figure."""
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(7,17,31,0.42)",
        font=dict(family="Inter, Arial, sans-serif", color="#C8D8E5", size=12),
        title=dict(font=dict(color="#E6F0F8", size=15), x=0.02, xanchor="left"),
        xaxis=dict(
            gridcolor="rgba(56,189,248,0.10)",
            zerolinecolor="rgba(56,189,248,0.18)",
            linecolor="#1E3A52",
            tickfont=dict(color="#8FA9BF"),
            title_font=dict(color="#8FA9BF"),
        ),
        yaxis=dict(
            gridcolor="rgba(56,189,248,0.10)",
            zerolinecolor="rgba(56,189,248,0.18)",
            linecolor="#1E3A52",
            tickfont=dict(color="#8FA9BF"),
            title_font=dict(color="#8FA9BF"),
        ),
        legend=dict(
            bgcolor="rgba(7,17,31,0.68)",
            bordercolor="#1E3A52",
            borderwidth=1,
            font=dict(color="#C8D8E5"),
        ),
        hoverlabel=dict(
            bgcolor="#10233A",
            bordercolor="#38BDF8",
            font=dict(color="#E6F0F8"),
        ),
    )
    return figure
