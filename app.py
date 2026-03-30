"""
app.py
------
Streamlit frontend for the Toxic Comment Detector.

Run:
    streamlit run app.py
"""

import os
import sys
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import time

# ---------------------------------------------------------------------------
# Path setup — ensure project root is importable
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.predict import predict
from utils.preprocess import highlight_toxic_words

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Toxic Comment Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS — clean, editorial, utilitarian
# ---------------------------------------------------------------------------

MAIN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

/* CSS variables — single source of truth */
:root {
    --bg:        #ffffff;
    --bg-subtle: #f4f5f7;
    --border:    #d0d5dd;
    --border-strong: #9aa3af;
    --text:      #111318;
    --text-muted:#5a6270;
    --sidebar-bg:#111318;
    --sidebar-text: #e8eaed;
    --sidebar-muted: #737b87;
    --red:       #c0392b;
    --green:     #1e7d3a;
    --amber:     #b45309;
}

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 14px;
}

/* ── background ── */
.stApp {
    background-color: var(--bg);
    color: var(--text);
}

/* ── sidebar ── */
section[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg);
    border-right: none;
}
section[data-testid="stSidebar"] * {
    color: var(--sidebar-text) !important;
}
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label {
    color: var(--sidebar-muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
section[data-testid="stSidebar"] hr {
    border-color: #252a32 !important;
}
section[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 500;
}

/* ── page header ── */
.page-header {
    display: flex;
    align-items: baseline;
    gap: 1rem;
    padding: 2rem 0 1.25rem 0;
    border-bottom: 2px solid var(--text);
    margin-bottom: 2rem;
}
.page-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.35rem;
    font-weight: 500;
    color: var(--text);
    margin: 0;
    letter-spacing: -0.02em;
}
.page-meta {
    font-size: 0.78rem;
    color: var(--text-muted);
    font-weight: 300;
    letter-spacing: 0.03em;
}

/* ── labels / section headers ── */
.label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}

/* ── verdict strip ── */
.verdict-strip {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 1rem 1.25rem;
    border: 1.5px solid var(--text);
    background: var(--text);
    color: #ffffff;
    margin-bottom: 1.5rem;
}
.verdict-strip.safe {
    background: var(--bg-subtle);
    color: var(--text);
    border-color: var(--border-strong);
}
.verdict-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.05rem;
    font-weight: 500;
    letter-spacing: 0.04em;
}
.verdict-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}
.verdict-dot.toxic { background: var(--red); }
.verdict-dot.safe  { background: var(--green); }

/* ── stat blocks ── */
.stat-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.stat-block {
    background: var(--bg-subtle);
    padding: 1rem 1.25rem;
}
.stat-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 500;
    color: var(--text);
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.stat-desc {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── highlight box ── */
.highlight-box {
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    padding: 1rem 1.25rem;
    font-size: 0.95rem;
    line-height: 1.75;
    color: var(--text);
}

/* ── text area ── */
.stTextArea textarea {
    background: var(--bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0 !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.9rem !important;
    line-height: 1.6 !important;
}
.stTextArea textarea:focus {
    border-color: var(--text) !important;
    box-shadow: none !important;
}

/* ── buttons ── */
.stButton > button {
    background: var(--text) !important;
    color: #ffffff !important;
    border: 1.5px solid var(--text) !important;
    border-radius: 0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em !important;
    padding: 0.5rem 1.25rem !important;
    transition: background 0.15s, color 0.15s !important;
}
.stButton > button:hover {
    background: var(--bg) !important;
    color: var(--text) !important;
}

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 2px solid var(--text);
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--text-muted);
    background: transparent;
    border-radius: 0 !important;
    padding: 0.5rem 1.25rem !important;
    border-bottom: 3px solid transparent;
    transition: color 0.15s;
}
.stTabs [aria-selected="true"] {
    color: var(--text) !important;
    background: transparent !important;
    border-bottom: 3px solid var(--text) !important;
}

/* ── progress bar ── */
.stProgress > div > div > div {
    background: var(--text);
    border-radius: 0 !important;
}
.stProgress > div > div {
    background: var(--border);
    border-radius: 0 !important;
}

/* ── dataframe ── */
.stDataFrame {
    border: 1px solid var(--border);
    font-size: 0.82rem;
}

/* ── select / radio ── */
.stSelectbox > div > div {
    border-radius: 0 !important;
}

/* ── metrics ── */
[data-testid="stMetric"] {
    background: transparent;
}
[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.1rem;
    color: var(--text);
}
[data-testid="stMetricLabel"] {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
}

/* ── divider ── */
hr {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.25rem 0;
}

/* ── download button ── */
[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    color: var(--text) !important;
    border: 1.5px solid var(--text) !important;
    border-radius: 0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.04em !important;
}
[data-testid="stDownloadButton"] > button:hover {
    background: var(--text) !important;
    color: #ffffff !important;
}

/* ── footer ── */
.footer {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    letter-spacing: 0.04em;
}

/* ── code blocks ── */
.stCode {
    border-radius: 0 !important;
}
</style>
"""

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    with st.sidebar:
        st.markdown("### Settings")
        st.divider()

        theme = st.radio(
            "Theme",
            options=["Dark sidebar / Light page", "System default"],
            index=0,
            key="theme",
        )

        st.divider()

        model_choice = st.selectbox(
            "Model",
            options=["Baseline (TF-IDF + LogReg)", "Advanced (BERT)"],
            index=0,
            key="model_select",
            help="Baseline is fast. BERT requires internet on first load.",
        )

        st.divider()

        threshold = st.slider(
            "Toxicity threshold (%)",
            min_value=10,
            max_value=90,
            value=50,
            step=5,
            key="threshold",
            help="Comments scoring above this are flagged as toxic.",
        )

        st.divider()

        st.markdown("### Categories")
        st.markdown(
            "Toxic · Severe Toxic · Obscene · Threat · Insult · Identity Hate"
        )

        st.divider()

        st.markdown("### Links")
        st.markdown(
            "[Jigsaw Dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)  \n"
            "[toxic-bert on HuggingFace](https://huggingface.co/unitary/toxic-bert)"
        )

    return theme, model_choice, threshold


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

CATEGORY_COLORS = {
    "Toxic":         "#c0392b",
    "Severe Toxic":  "#922b21",
    "Obscene":       "#d68910",
    "Threat":        "#7d6608",
    "Insult":        "#1a5276",
    "Identity Hate": "#6c3483",
}


def build_bar_chart(label_scores: dict) -> go.Figure:
    labels = list(label_scores.keys())
    scores = list(label_scores.values())
    colors = [CATEGORY_COLORS.get(lbl, "#888880") for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{s:.1f}" for s in scores],
            textposition="outside",
            textfont=dict(size=11, color="#111318", family="IBM Plex Mono"),
            hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        xaxis=dict(
            title=dict(text="Score (%)", font=dict(color="#5a6270", size=10, family="IBM Plex Mono")),
            range=[0, 115],
            tickfont=dict(color="#5a6270", size=10, family="IBM Plex Mono"),
            gridcolor="#e2e5ea",
            showgrid=True,
            zeroline=False,
        ),
        yaxis=dict(
            tickfont=dict(size=11, color="#111318", family="IBM Plex Sans"),
            gridcolor="#e2e5ea",
            showgrid=False,
        ),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(l=10, r=55, t=20, b=30),
        height=260,
        showlegend=False,
    )
    return fig


def build_gauge(score: float) -> go.Figure:
    if score < 30:
        bar_color = "#1e7d3a"
    elif score < 60:
        bar_color = "#b45309"
    else:
        bar_color = "#c0392b"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={
                "suffix": "%",
                "font": {"size": 32, "color": "#111318", "family": "IBM Plex Mono"},
            },
            domain={"x": [0, 1], "y": [0, 1]},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#5a6270",
                    "tickfont": {"color": "#5a6270", "size": 9, "family": "IBM Plex Mono"},
                },
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": "#ffffff",
                "borderwidth": 0,
                "steps": [
                    {"range": [0,   30],  "color": "rgba(30,125,58,0.1)"},
                    {"range": [30,  60],  "color": "rgba(180,83,9,0.1)"},
                    {"range": [60, 100],  "color": "rgba(192,57,43,0.1)"},
                ],
                "threshold": {
                    "line": {"color": "#111318", "width": 2},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#ffffff",
        font={"color": "#111318", "family": "IBM Plex Mono"},
        margin=dict(l=20, r=20, t=20, b=10),
        height=200,
    )
    return fig


# ---------------------------------------------------------------------------
# Single comment tab
# ---------------------------------------------------------------------------

def render_single_tab(model_backend: str, threshold: float):
    st.markdown('<p class="label">Comment input</p>', unsafe_allow_html=True)

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        if st.button("Load toxic sample", use_container_width=True):
            st.session_state["input_text"] = "You are such an idiot. I hate you, go die you worthless loser."
    with col_s2:
        if st.button("Load safe sample", use_container_width=True):
            st.session_state["input_text"] = "I really enjoyed your presentation — very informative and well organised."
    with col_s3:
        if st.button("Load threat sample", use_container_width=True):
            st.session_state["input_text"] = "Watch your back. I know where you live and I will make you regret this."

    text_input = st.text_area(
        label="comment_input",
        label_visibility="collapsed",
        placeholder="Paste or type a comment here…",
        height=120,
        key="input_text",
        max_chars=2000,
    )

    char_count = len(text_input)
    st.caption(f"{char_count} / 2000 characters")

    run = st.button("Analyse", type="primary", use_container_width=False)

    if run:
        if not text_input.strip():
            st.warning("Enter a comment first.")
            return

        with st.spinner("Running model…"):
            try:
                t0 = time.time()
                result = predict(text_input, model=model_backend)
                elapsed = time.time() - t0
                is_toxic = result["toxicity_score"] >= threshold
                result["is_toxic"] = is_toxic
                result["verdict"] = "TOXIC" if is_toxic else "NON-TOXIC"
            except Exception as e:
                st.error(f"Error: {e}")
                if "BERT" in str(e) or "bert" in str(e):
                    st.info("Switch to the Baseline model in the sidebar and try again.")
                return

        st.divider()

        # Verdict strip
        dot_class = "toxic" if is_toxic else "safe"
        label_text = "TOXIC" if is_toxic else "NON-TOXIC"
        strip_class = "verdict-strip" if is_toxic else "verdict-strip safe"
        st.markdown(
            f'<div class="{strip_class}">'
            f'<span class="verdict-dot {dot_class}"></span>'
            f'<span class="verdict-label">{label_text}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Stats row
        model_label = "Baseline" if model_backend == "baseline" else "BERT"
        st.markdown(
            f'<div class="stat-row">'
            f'  <div class="stat-block">'
            f'    <div class="stat-num">{result["toxicity_score"]:.1f}%</div>'
            f'    <div class="stat-desc">Toxicity score</div>'
            f'  </div>'
            f'  <div class="stat-block">'
            f'    <div class="stat-num">{model_label}</div>'
            f'    <div class="stat-desc">Model</div>'
            f'  </div>'
            f'  <div class="stat-block">'
            f'    <div class="stat-num">{elapsed:.3f}s</div>'
            f'    <div class="stat-desc">Inference time</div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Gauge + bar chart
        g_col, b_col = st.columns([1, 1.6])
        with g_col:
            st.markdown('<p class="label">Overall score</p>', unsafe_allow_html=True)
            fig_gauge = build_gauge(result["toxicity_score"])
            st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})
        with b_col:
            st.markdown('<p class="label">Category breakdown</p>', unsafe_allow_html=True)
            fig_bar = build_bar_chart(result["label_scores"])
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

        st.divider()

        # Highlighted text
        st.markdown('<p class="label">Flagged words</p>', unsafe_allow_html=True)
        highlighted_html = highlight_toxic_words(text_input)
        st.markdown(
            f'<div class="highlight-box">{highlighted_html}</div>',
            unsafe_allow_html=True,
        )

        # Detail table
        st.divider()
        st.markdown('<p class="label">Full label breakdown</p>', unsafe_allow_html=True)

        rows = []
        for label, score in result["label_scores"].items():
            flagged = "Yes" if score >= threshold else "No"
            rows.append({"Category": label, "Score": f"{score:.2f}%", "Flagged": flagged})

        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# Batch tab
# ---------------------------------------------------------------------------

def render_batch_tab(model_backend: str, threshold: float):
    st.markdown('<p class="label">Batch input — one comment per line</p>', unsafe_allow_html=True)

    default_comments = (
        "I love this project, great work everyone!\n"
        "You are so stupid, just shut up and leave.\n"
        "Can you recommend a good tutorial for this?\n"
        "I hate you, you worthless piece of trash.\n"
        "The weather today is absolutely beautiful.\n"
        "Kill yourself, nobody wants you here."
    )

    batch_text = st.text_area(
        label="batch_input",
        label_visibility="collapsed",
        value=default_comments,
        height=200,
        placeholder="One comment per line…",
        key="batch_input",
    )

    run_batch = st.button("Run moderation", type="primary")

    if run_batch:
        comments = [c.strip() for c in batch_text.split("\n") if c.strip()]
        if not comments:
            st.warning("Add at least one comment.")
            return

        rows = []
        progress = st.progress(0, text="Processing…")

        for i, comment in enumerate(comments):
            try:
                res = predict(comment, model=model_backend)
                is_toxic = res["toxicity_score"] >= threshold
                rows.append({
                    "Comment": comment[:80] + ("…" if len(comment) > 80 else ""),
                    "Verdict": "TOXIC" if is_toxic else "SAFE",
                    "Score": f"{res['toxicity_score']:.1f}%",
                    "Insult": f"{res['label_scores'].get('Insult', 0):.1f}%",
                    "Threat": f"{res['label_scores'].get('Threat', 0):.1f}%",
                    "Obscene": f"{res['label_scores'].get('Obscene', 0):.1f}%",
                })
            except Exception:
                rows.append({
                    "Comment": comment[:80],
                    "Verdict": "ERROR",
                    "Score": "—",
                    "Insult": "—",
                    "Threat": "—",
                    "Obscene": "—",
                })
            progress.progress((i + 1) / len(comments), text=f"{i+1} / {len(comments)}")
            time.sleep(0.05)

        progress.empty()

        df = pd.DataFrame(rows)
        toxic_n = sum(1 for r in rows if r["Verdict"] == "TOXIC")

        # Summary stats
        st.markdown(
            f'<div class="stat-row">'
            f'  <div class="stat-block"><div class="stat-num">{len(comments)}</div><div class="stat-desc">Total</div></div>'
            f'  <div class="stat-block"><div class="stat-num">{toxic_n}</div><div class="stat-desc">Toxic flagged</div></div>'
            f'  <div class="stat-block"><div class="stat-num">{len(comments)-toxic_n}</div><div class="stat-desc">Safe</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.dataframe(df, hide_index=True, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="moderation_results.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# API tab
# ---------------------------------------------------------------------------

def render_api_tab():
    st.markdown('<p class="label">FastAPI integration</p>', unsafe_allow_html=True)
    st.markdown("The detector ships with a REST API. Start it separately for programmatic access.")

    st.code("uvicorn api:app --host 0.0.0.0 --port 8000 --reload", language="bash")

    st.markdown("**`GET /health`**")
    st.code('curl http://localhost:8000/health', language="bash")
    st.code('{"status": "ok", "model": "toxic-comment-detector"}', language="json")

    st.markdown("**`POST /predict`**")
    st.code(
        'curl -X POST http://localhost:8000/predict \\\n'
        '     -H "Content-Type: application/json" \\\n'
        '     -d \'{"text": "You are an idiot!", "model": "baseline"}\'',
        language="bash",
    )
    st.code(
        '{\n'
        '  "is_toxic": true,\n'
        '  "verdict": "TOXIC",\n'
        '  "toxicity_score": 83.45,\n'
        '  "label_scores": {\n'
        '    "Toxic": 83.45,\n'
        '    "Severe Toxic": 12.34,\n'
        '    "Obscene": 45.67,\n'
        '    "Threat": 2.10,\n'
        '    "Insult": 78.90,\n'
        '    "Identity Hate": 5.32\n'
        '  }\n'
        '}',
        language="json",
    )

    st.markdown("**`POST /predict/batch`**")
    st.code(
        'curl -X POST http://localhost:8000/predict/batch \\\n'
        '     -H "Content-Type: application/json" \\\n'
        '     -d \'{"comments": ["Hello!", "I hate you"], "model": "baseline"}\'',
        language="bash",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    theme, model_choice, threshold = render_sidebar()

    st.markdown(MAIN_CSS, unsafe_allow_html=True)

    model_backend = "baseline" if "Baseline" in model_choice else "bert"

    # Header
    st.markdown(
        '<div class="page-header">'
        '<span class="page-title">Toxic Comment Detector</span>'
        '<span class="page-meta">NLP · multi-label classification · TF-IDF / BERT</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["Single analysis", "Batch moderation", "API reference"])

    with tab1:
        render_single_tab(model_backend, threshold)

    with tab2:
        render_batch_tab(model_backend, threshold)

    with tab3:
        render_api_tab()

    st.markdown(
        '<div class="footer">Toxic Comment Detector · scikit-learn + HuggingFace Transformers</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()