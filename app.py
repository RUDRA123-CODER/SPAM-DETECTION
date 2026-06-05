# ============================================================
# app.py  —  Professional Spam Email Classifier Dashboard v2
# Run with:   streamlit run app.py
# ============================================================

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
import io

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ─────────────────────────────────────────────────────────────
# CONSTANTS  — must mirror train.py exactly
# ─────────────────────────────────────────────────────────────
MAX_LEN        = 150
MODEL_PATH     = "spam_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title   = "SpamGuard AI",
    page_icon    = "🛡️",
    layout       = "wide",
    initial_sidebar_state = "expanded",
)

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS  —  dark cyber-terminal aesthetic
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

/* ── Root variables ─────────────────────────────────── */
:root {
    --bg:        #080b12;
    --surface:   #0e1420;
    --border:    #1c2333;
    --accent:    #00e5ff;
    --accent2:   #7b61ff;
    --spam-r:    #ff3b5c;
    --ham-g:     #00e676;
    --muted:     #5a6480;
    --text:      #d0dae8;
}

/* ── Global reset ───────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text);
}

/* ── Animated grid background ───────────────────────── */
.stApp {
    background-color: var(--bg) !important;
    background-image:
        linear-gradient(rgba(0,229,255,.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,229,255,.03) 1px, transparent 1px);
    background-size: 40px 40px;
}

/* ── Sidebar ────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Metric cards ───────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace !important;
    color: var(--accent) !important;
    font-size: 1.6rem !important;
}

/* ── Tabs ───────────────────────────────────────────── */
button[data-baseweb="tab"] {
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    color: var(--muted) !important;
    border-bottom: 2px solid transparent !important;
    background: transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}
[data-testid="stTabContent"] { padding-top: 1.5rem; }

/* ── Buttons ────────────────────────────────────────── */
.stButton > button {
    background: transparent !important;
    color: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: 1px !important;
    transition: all .2s !important;
}
.stButton > button:hover {
    background: var(--accent) !important;
    color: var(--bg) !important;
    box-shadow: 0 0 20px rgba(0,229,255,.3) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00e5ff22, #7b61ff22) !important;
    border-color: var(--accent2) !important;
    color: #fff !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 1.5rem !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: var(--bg) !important;
    box-shadow: 0 0 30px rgba(123,97,255,.4) !important;
}

/* ── Text area & file uploader ──────────────────────── */
textarea, .stTextArea textarea {
    background: #0b1020 !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    caret-color: var(--accent);
}
textarea:focus { border-color: var(--accent) !important; box-shadow: 0 0 12px rgba(0,229,255,.15) !important; }

[data-testid="stFileUploader"] {
    background: #0b1020 !important;
    border: 1px dashed var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}

/* ── Dividers ───────────────────────────────────────── */
hr { border-color: var(--border) !important; }

/* ── DataFrames ─────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* ── Custom HTML components ─────────────────────────── */
.hero {
    font-family: 'Space Mono', monospace;
    font-size: clamp(1.6rem, 3vw, 2.8rem);
    font-weight: 700;
    background: linear-gradient(90deg, #00e5ff, #7b61ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
    letter-spacing: -1px;
}
.hero-sub {
    color: var(--muted);
    font-size: 0.95rem;
    margin-top: 0.4rem;
    letter-spacing: 0.5px;
}
.verdict-spam {
    background: linear-gradient(135deg, #ff3b5c18, #ff3b5c08);
    border: 1px solid #ff3b5c55;
    border-left: 4px solid #ff3b5c;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
}
.verdict-ham {
    background: linear-gradient(135deg, #00e67618, #00e67608);
    border: 1px solid #00e67655;
    border-left: 4px solid #00e676;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
}
.verdict-label {
    font-family: 'Space Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: 2px;
}
.verdict-spam .verdict-label { color: #ff3b5c; }
.verdict-ham  .verdict-label { color: #00e676; }
.verdict-desc {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 0.3rem;
}
.stat-chip {
    display: inline-block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.75rem;
    font-family: 'Space Mono', monospace;
    color: var(--accent);
    margin: 2px;
}
.section-head {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.8rem;
}
.info-block {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    font-size: 0.85rem;
    line-height: 1.7;
    color: var(--text);
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# MODULE 1 — Artifact Loading
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    """
    Loads and caches the Keras model + fitted Tokenizer.
    Cached with @st.cache_resource so they are not reloaded on every rerun.

    Returns (model, tokenizer) or (None, None) if files are missing.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        return None, None
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


# ─────────────────────────────────────────────────────────────
# MODULE 2 — Core Prediction Logic
# ─────────────────────────────────────────────────────────────
def predict_message(text: str, model, tokenizer) -> dict:
    """
    Preprocesses a single message and returns structured prediction info.

    Parameters
    ----------
    text      : raw message string
    model     : loaded Keras BiLSTM model
    tokenizer : fitted Keras Tokenizer

    Returns
    -------
    dict with keys:
        label       : "SPAM" or "HAM"
        spam_prob   : float — raw model output (P(spam))
        ham_prob    : float — 1 - spam_prob
        confidence  : float — probability of the predicted class
        word_count  : int
        char_count  : int
    """
    cleaned   = text.lower().strip()
    sequence  = tokenizer.texts_to_sequences([cleaned])
    padded    = pad_sequences(sequence, maxlen=MAX_LEN,
                              padding="post", truncating="post")
    spam_prob = float(model.predict(padded, verbose=0)[0][0])
    ham_prob  = 1.0 - spam_prob
    label     = "SPAM" if spam_prob >= 0.5 else "HAM"
    confidence = spam_prob if label == "SPAM" else ham_prob

    return {
        "label"      : label,
        "spam_prob"  : spam_prob,
        "ham_prob"   : ham_prob,
        "confidence" : confidence,
        "word_count" : len(cleaned.split()),
        "char_count" : len(cleaned),
    }


def predict_batch(texts: list[str], model, tokenizer) -> pd.DataFrame:
    """
    Vectorised batch prediction for a list of messages.

    Returns a DataFrame with columns:
        message, label, spam_probability, ham_probability, confidence
    """
    results = []
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            results.append({
                "message"         : str(text),
                "label"           : "INVALID",
                "spam_probability": 0.0,
                "ham_probability" : 0.0,
                "confidence"      : 0.0,
            })
            continue
        pred = predict_message(text, model, tokenizer)
        results.append({
            "message"         : text[:120] + ("…" if len(text) > 120 else ""),
            "label"           : pred["label"],
            "spam_probability": round(pred["spam_prob"]  * 100, 1),
            "ham_probability" : round(pred["ham_prob"]   * 100, 1),
            "confidence"      : round(pred["confidence"] * 100, 1),
        })
    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────
# MODULE 3 — Plotly Chart Builders
# ─────────────────────────────────────────────────────────────
DARK_LAYOUT = dict(
    paper_bgcolor = "rgba(0,0,0,0)",
    plot_bgcolor  = "rgba(0,0,0,0)",
    font          = dict(family="DM Sans", color="#d0dae8"),
)
# Default margin — each chart sets its own explicitly to avoid duplicate-kwarg errors
_MARGIN_DEFAULT = dict(t=30, b=10, l=10, r=10)

def gauge_chart(spam_prob: float) -> go.Figure:
    """
    Animated half-gauge showing Spam Probability (0–100%).
    Red zone > 50%, green zone < 50%.
    """
    pct   = spam_prob * 100
    color = "#ff3b5c" if spam_prob >= 0.5 else "#00e676"

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = pct,
        number= {"suffix": "%", "font": {"size": 36, "family": "Space Mono",
                                          "color": color}},
        delta = {"reference": 50, "increasing": {"color": "#ff3b5c"},
                 "decreasing": {"color": "#00e676"}},
        gauge = {
            "axis"     : {"range": [0, 100], "tickwidth": 1,
                          "tickcolor": "#1c2333",
                          "tickfont": {"color": "#5a6480"}},
            "bar"      : {"color": color, "thickness": 0.25},
            "bgcolor"  : "#0e1420",
            "borderwidth": 0,
            "steps"    : [
                {"range": [0,  50], "color": "#0e2a1e"},   # dark green tint
                {"range": [50, 100], "color": "#2a0e14"},  # dark red tint
            ],
            "threshold": {
                "line" : {"color": color, "width": 3},
                "thickness": 0.8,
                "value": pct,
            },
        },
        title = {"text": "SPAM PROBABILITY", "font": {
                     "size": 11, "family": "Space Mono",
                     "color": "#5a6480"}},
    ))
    fig.update_layout(height=220, margin=_MARGIN_DEFAULT, **DARK_LAYOUT)
    return fig


def prob_bar_chart(spam_prob: float) -> go.Figure:
    """Horizontal bar showing Spam vs Ham probability split."""
    ham_prob = 1.0 - spam_prob
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=["Probability"], x=[ham_prob * 100],
        name="HAM", orientation="h",
        marker_color="#00e676",
        text=[f"HAM {ham_prob*100:.1f}%"], textposition="inside",
        insidetextfont=dict(color="#080b12", family="Space Mono", size=12),
    ))
    fig.add_trace(go.Bar(
        y=["Probability"], x=[spam_prob * 100],
        name="SPAM", orientation="h",
        marker_color="#ff3b5c",
        text=[f"SPAM {spam_prob*100:.1f}%"], textposition="inside",
        insidetextfont=dict(color="#fff", family="Space Mono", size=12),
    ))
    fig.update_layout(
        barmode="stack", height=90,
        xaxis=dict(showticklabels=False, range=[0, 100]),
        yaxis=dict(showticklabels=False),
        showlegend=False,
        margin=dict(t=0, b=0, l=0, r=0),
        **DARK_LAYOUT,
    )
    return fig


def pie_chart(spam_count: int, ham_count: int) -> go.Figure:
    """Donut pie chart for batch results summary."""
    fig = go.Figure(go.Pie(
        labels=["HAM ✅", "SPAM 🚫"],
        values=[ham_count, spam_count],
        hole=0.55,
        marker_colors=["#00e676", "#ff3b5c"],
        textfont=dict(family="Space Mono", size=13),
        textinfo="label+percent",
        hovertemplate="%{label}: %{value} messages<extra></extra>",
    ))
    fig.update_layout(
        height=320,
        margin=_MARGIN_DEFAULT,
        annotations=[dict(
            text=f"<b>{spam_count + ham_count}</b><br><span style='font-size:10px'>messages</span>",
            x=0.5, y=0.5, font_size=18,
            showarrow=False, font_color="#d0dae8",
            font_family="Space Mono",
        )],
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0.5,
                    xanchor="center", font_color="#d0dae8"),
        **DARK_LAYOUT,
    )
    return fig


def confidence_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of confidence scores split by label."""
    spam_df = df[df["label"] == "SPAM"]
    ham_df  = df[df["label"] == "HAM"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=ham_df["confidence"], name="HAM",
        marker_color="#00e676", opacity=0.75,
        xbins=dict(start=0, end=100, size=5),
    ))
    fig.add_trace(go.Histogram(
        x=spam_df["confidence"], name="SPAM",
        marker_color="#ff3b5c", opacity=0.75,
        xbins=dict(start=0, end=100, size=5),
    ))
    fig.update_layout(
        barmode="overlay", height=260,
        margin=_MARGIN_DEFAULT,
        xaxis_title="Confidence (%)",
        yaxis_title="Count",
        legend=dict(font_color="#d0dae8"),
        **DARK_LAYOUT,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# MODULE 4 — Sidebar
# ─────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="hero" style="font-size:1.4rem;">🛡️ SpamGuard<br><span style="color:#7b61ff">AI</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-sub">v2.0 — Bidirectional LSTM</div>', unsafe_allow_html=True)
        st.divider()

        # ── Project Info ─────────────────────────────────────
        st.markdown('<div class="section-head">📋 Project Info</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-block">
        <b>Dataset</b><br>UCI SMS Spam Collection<br>~5,574 labelled messages<br><br>
        <b>Algorithm</b><br>Bidirectional LSTM<br>with Embedding + Dropout<br><br>
        <b>Framework</b><br>TensorFlow / Keras 2.x
        </div>
        """, unsafe_allow_html=True)

        # ── Model Stats ──────────────────────────────────────
        st.markdown('<div class="section-head">📊 Model Stats</div>', unsafe_allow_html=True)
        stats = {
            "Test Accuracy" : "~98%",
            "Spam Recall"   : "~97%",
            "Ham Precision" : "~99%",
            "Vocab Size"    : "10,000",
            "Sequence Len"  : "150 tokens",
            "LSTM Units"    : "64 (BiDir)",
        }
        html_chips = "".join(
            f'<span class="stat-chip">{k}: {v}</span>' for k, v in stats.items()
        )
        st.markdown(html_chips, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # ── How to Use ───────────────────────────────────────
        st.markdown('<div class="section-head">💡 How to Use</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-block">
        <b>Single Mode</b><br>
        Paste any email or SMS text into the text area and click <b>Analyse</b>.<br><br>
        <b>Batch Mode</b><br>
        Upload a <code>.csv</code> (one column named <code>message</code>) or a <code>.txt</code>
        (one message per line). The app will classify every row and let you download results.
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        # Reload button clears the model cache
        if st.button("🔄 Reload Model"):
            st.cache_resource.clear()
            st.rerun()
        st.caption("SpamGuard AI · College Project")


# ─────────────────────────────────────────────────────────────
# MODULE 5 — Single Prediction Tab
# ─────────────────────────────────────────────────────────────

# 3 Spam + 3 Ham realistic samples
SPAM_SAMPLES = {
    "🚫 Prize Scam" : (
        "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! "
        "To claim, call 09061701461. Valid 12 hours only. T&C apply. Reply STOP to opt out."
    ),
    "🚫 Phishing"   : (
        "URGENT: Your bank account has been suspended due to suspicious activity. "
        "Verify your identity immediately at http://secure-bank-verify.biz or your account will be closed within 24 hours."
    ),
    "🚫 Fake Offer" : (
        "Congratulations! You've been pre-approved for a FREE iPhone 15. "
        "Limited slots available. Click NOW: http://free-iphone-claim.net — Offer expires TONIGHT!"
    ),
}

HAM_SAMPLES = {
    "✅ Work Email"  : (
        "Hi team, just a reminder that the quarterly review meeting is scheduled for Thursday at 10 AM in Conference Room B. "
        "Please bring your progress reports. Let me know if you have any conflicts."
    ),
    "✅ Friend Text" : (
        "Hey! Are you free this Saturday evening? A few of us are planning to catch the new movie and grab dinner after. "
        "Would love for you to join if you're around."
    ),
    "✅ Family SMS"  : (
        "Mom called. She says dinner is at 7 PM on Sunday. Don't forget to bring the dessert you promised last time. "
        "Also pick up some bread on the way. See you then!"
    ),
}


def _render_prediction_results(pred: dict) -> None:
    """Shared helper — renders verdict banner, metrics, and charts for a prediction dict."""
    st.markdown("---")

    if pred["label"] == "SPAM":
        st.markdown("""
        <div class="verdict-spam">
            <div class="verdict-label">🚫 SPAM DETECTED</div>
            <div class="verdict-desc">This message exhibits patterns commonly associated with unsolicited spam.</div>
        </div>""", unsafe_allow_html=True)
        gauge_color = "#ff3b5c"
    else:
        st.markdown("""
        <div class="verdict-ham">
            <div class="verdict-label">✅ LEGITIMATE (HAM)</div>
            <div class="verdict-desc">This message appears to be genuine and non-spam.</div>
        </div>""", unsafe_allow_html=True)
        gauge_color = "#00e676"

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Verdict",    pred["label"])
    m2.metric("Confidence", f"{pred['confidence']*100:.1f}%")
    m3.metric("Word Count", pred["word_count"])
    m4.metric("Char Count", pred["char_count"])

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    ch1, ch2 = st.columns([1, 1.2])
    with ch1:
        st.markdown('<div class="section-head">Spam Probability Gauge</div>', unsafe_allow_html=True)
        st.plotly_chart(gauge_chart(pred["spam_prob"]),
                        use_container_width=True, config={"displayModeBar": False})
    with ch2:
        st.markdown('<div class="section-head">Spam vs Ham Split</div>', unsafe_allow_html=True)
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.plotly_chart(prob_bar_chart(pred["spam_prob"]),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown(f'<div class="section-head" style="margin-top:1rem;">Confidence Bar</div>',
                    unsafe_allow_html=True)
        st.progress(pred["confidence"])
        st.markdown(
            f'<div style="text-align:right;font-family:Space Mono;color:{gauge_color};'
            f'font-size:0.9rem;margin-top:-0.5rem;">{pred["confidence"]*100:.1f}%</div>',
            unsafe_allow_html=True,
        )


def render_single_tab(model, tokenizer):
    # ── SESSION STATE INIT ────────────────────────────────────
    # Initialise all state keys on first load
    if "email_input"    not in st.session_state:
        st.session_state["email_input"]    = ""   # text area content
    if "auto_predict"   not in st.session_state:
        st.session_state["auto_predict"]   = False  # flag: run predict without clicking button
    if "sample_result"  not in st.session_state:
        st.session_state["sample_result"]  = None   # cached result for auto-triggered predictions

    # ── QUICK SAMPLE BUTTONS ─────────────────────────────────
    st.markdown('<div class="section-head">🚫 Spam Samples</div>', unsafe_allow_html=True)
    spam_cols = st.columns(len(SPAM_SAMPLES))
    for col, (label, text) in zip(spam_cols, SPAM_SAMPLES.items()):
        if col.button(label, use_container_width=True, key=f"sample_{label}"):
            # Update state → fills text area AND schedules auto-predict
            st.session_state["email_input"]   = text
            st.session_state["auto_predict"]  = True
            st.session_state["sample_result"] = None   # clear stale result
            st.rerun()

    st.markdown('<div class="section-head" style="margin-top:0.8rem;">✅ Ham Samples</div>',
                unsafe_allow_html=True)
    ham_cols = st.columns(len(HAM_SAMPLES))
    for col, (label, text) in zip(ham_cols, HAM_SAMPLES.items()):
        if col.button(label, use_container_width=True, key=f"sample_{label}"):
            st.session_state["email_input"]   = text
            st.session_state["auto_predict"]  = True
            st.session_state["sample_result"] = None
            st.rerun()

    # ── TEXT AREA ─────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    user_text = st.text_area(
        "✉️  Paste your email / SMS message:",
        value       = st.session_state["email_input"],
        height      = 160,
        placeholder = "Type or paste a message here, or click a sample above…",
        key         = "text_area_widget",
    )
    # Keep session state in sync when user types manually
    st.session_state["email_input"] = user_text

    # ── ACTION BUTTONS ────────────────────────────────────────
    btn_col1, btn_col2, _ = st.columns([1.3, 1, 5])
    analyse_btn = btn_col1.button("🔍  Analyse", type="primary")
    clear_btn   = btn_col2.button("✕  Clear")

    # Clear resets everything
    if clear_btn:
        st.session_state["email_input"]   = ""
        st.session_state["auto_predict"]  = False
        st.session_state["sample_result"] = None
        st.rerun()

    # ── AUTO-PREDICT (triggered by sample button click) ───────
    # When auto_predict flag is True, run inference immediately without
    # the user needing to press Analyse — this is the key UX upgrade.
    if st.session_state["auto_predict"] and st.session_state["email_input"].strip():
        with st.spinner("Running model inference…"):
            st.session_state["sample_result"] = predict_message(
                st.session_state["email_input"], model, tokenizer
            )
        st.session_state["auto_predict"] = False   # consume the flag

    # ── MANUAL ANALYSE ────────────────────────────────────────
    if analyse_btn:
        if not user_text.strip():
            st.warning("⚠️  Please enter a message before clicking Analyse.")
            return
        with st.spinner("Running model inference…"):
            st.session_state["sample_result"] = predict_message(user_text, model, tokenizer)

    # ── RENDER RESULTS ────────────────────────────────────────
    # Results are shown whether triggered by sample button or Analyse button
    if st.session_state["sample_result"] is not None:
        _render_prediction_results(st.session_state["sample_result"])


# ─────────────────────────────────────────────────────────────
# MODULE 6 — Batch Prediction Tab
# ─────────────────────────────────────────────────────────────
def render_batch_tab(model, tokenizer):
    st.markdown('<div class="section-head">Upload a file to classify multiple messages at once</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="info-block" style="margin-bottom:1.2rem;">
    <b>Accepted formats:</b><br>
    • <code>.csv</code> — must contain a column named <b><code>message</code></b><br>
    • <code>.txt</code> — one message per line
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop your file here",
        type=["csv", "txt"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        return

    # ── Parse file ────────────────────────────────────────────
    try:
        if uploaded.name.endswith(".csv"):
            df_raw = pd.read_csv(uploaded)
            if "message" not in df_raw.columns:
                st.error("❌  Your CSV must contain a column named **`message`**.")
                return
            messages = df_raw["message"].astype(str).tolist()
        else:  # .txt
            content  = uploaded.read().decode("utf-8", errors="ignore")
            messages = [line.strip() for line in content.splitlines() if line.strip()]

        if not messages:
            st.warning("⚠️  The uploaded file appears to be empty.")
            return

        st.success(f"✔  Loaded **{len(messages)}** messages. Running predictions…")

    except Exception as e:
        st.error(f"❌  Could not parse file: {e}")
        return

    # ── Run batch predictions ─────────────────────────────────
    with st.spinner(f"Classifying {len(messages)} messages…"):
        result_df = predict_batch(messages, model, tokenizer)

    spam_count = int((result_df["label"] == "SPAM").sum())
    ham_count  = int((result_df["label"] == "HAM").sum())
    inv_count  = int((result_df["label"] == "INVALID").sum())

    # ── Summary metrics ───────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-head">Batch Summary</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Messages", len(messages))
    s2.metric("🚫 Spam",        spam_count)
    s3.metric("✅ Ham",         ham_count)
    s4.metric("⚠️ Invalid",     inv_count)

    # ── Charts ────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.5])

    with c1:
        st.markdown('<div class="section-head">Spam vs Ham Distribution</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(pie_chart(spam_count, ham_count),
                        use_container_width=True, config={"displayModeBar": False})

    with c2:
        st.markdown('<div class="section-head">Confidence Score Distribution</div>',
                    unsafe_allow_html=True)
        valid_df = result_df[result_df["label"] != "INVALID"]
        if not valid_df.empty:
            st.plotly_chart(confidence_histogram(valid_df),
                            use_container_width=True, config={"displayModeBar": False})

    # ── Full results table ────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-head">Full Results Table</div>', unsafe_allow_html=True)

    # Colour-code the label column
    def highlight_label(val):
        if val == "SPAM":
            return "background-color:#ff3b5c22;color:#ff3b5c;font-weight:700"
        elif val == "HAM":
            return "background-color:#00e67622;color:#00e676;font-weight:700"
        return ""

    styled = result_df.style.applymap(highlight_label, subset=["label"])
    st.dataframe(styled, use_container_width=True, height=320)

    # ── Download button ───────────────────────────────────────
    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label     = "⬇️  Download Results as CSV",
        data      = csv_bytes,
        file_name = "spam_classification_results.csv",
        mime      = "text/csv",
    )


# ─────────────────────────────────────────────────────────────
# MAIN APP ENTRY POINT
# ─────────────────────────────────────────────────────────────
def main():
    # ── GLOBAL SESSION STATE INIT ─────────────────────────────
    # Initialise here so state exists before any widget renders.
    # Keys are checked with 'not in' so they are never reset on reruns.
    for key, default in [
        ("email_input",   ""),
        ("auto_predict",  False),
        ("sample_result", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    render_sidebar()

    # ── Hero header ───────────────────────────────────────────
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown('<div class="hero">SpamGuard AI<br>Email Classifier</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-sub">Bidirectional LSTM · TensorFlow/Keras · UCI SMS Spam Collection</div>', unsafe_allow_html=True)
    with h2:
        st.markdown("<br>", unsafe_allow_html=True)
        if os.path.exists(MODEL_PATH):
            st.markdown(
                '<div style="text-align:right;">'
                '<span class="stat-chip">🟢 Model Loaded</span>'
                '</div>', unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div style="text-align:right;">'
                '<span class="stat-chip" style="color:#ff3b5c;border-color:#ff3b5c;">🔴 No Model</span>'
                '</div>', unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    # ── Load model ────────────────────────────────────────────
    model, tokenizer = load_artifacts()
    if model is None:
        st.error(
            "**Model not found.**\n\n"
            "Run `python train.py` first to train and save the model, "
            "then refresh this page."
        )
        st.stop()

    # ── Mode tabs ─────────────────────────────────────────────
    tab_single, tab_batch = st.tabs(
        ["  ✉️  Single Prediction  ", "  📂  Batch Prediction  "]
    )

    with tab_single:
        render_single_tab(model, tokenizer)

    with tab_batch:
        render_batch_tab(model, tokenizer)


if __name__ == "__main__":
    main()
