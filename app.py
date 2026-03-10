import streamlit as st
import numpy as np
import pickle
import json
import os

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Default Risk Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; }

    .hero-card {
        background: linear-gradient(135deg, #1a1f2e, #0f1117);
        border: 1px solid #2a3040;
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 24px;
        text-align: center;
    }
    .hero-title {
        font-size: 32px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .hero-sub { color: #64748b; font-size: 15px; }

    .result-card {
        border-radius: 14px;
        padding: 24px 28px;
        margin-top: 16px;
        text-align: center;
    }
    .result-low      { background: rgba(0,200,120,0.08); border: 2px solid rgba(0,200,120,0.35); }
    .result-medium   { background: rgba(245,158,11,0.08); border: 2px solid rgba(245,158,11,0.35); }
    .result-high     { background: rgba(239,68,68,0.08); border: 2px solid rgba(239,68,68,0.35); }
    .result-veryhigh { background: rgba(185,28,28,0.1);  border: 2px solid rgba(185,28,28,0.5); }

    .metric-box {
        background: #1a1f2e;
        border: 1px solid #2a3040;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .metric-val { font-size: 28px; font-weight: 800; color: #00e5a0; }
    .metric-lbl { font-size: 12px; color: #64748b; margin-top: 4px; }

    .section-header {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #475569;
        margin: 20px 0 10px;
        padding-bottom: 6px;
        border-bottom: 1px solid #1e2330;
    }
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"] label { color: #94a3b8 !important; font-size: 13px !important; }
</style>
""", unsafe_allow_html=True)

# ── Load Artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    base = os.path.dirname(__file__)
    with open(os.path.join(base, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(base, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(base, "feature_names.json")) as f:
        features = json.load(f)
    return model, scaler, features

try:
    model, scaler, feature_names = load_model()
    MODEL_OK = True
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    MODEL_OK = False
    st.stop()

# ── Helper ────────────────────────────────────────────────────────────────────
def engineer_features(d):
    bills    = [d[f"BILL_AMT{i}"] for i in range(1,7)]
    pays     = [d[f"PAY_AMT{i}"]  for i in range(1,7)]
    statuses = [d[f"PAY_{i}"]     for i in range(1,7)]
    d["AVG_BILL_AMT"]   = np.mean(bills)
    d["AVG_PAY_AMT"]    = np.mean(pays)
    d["UTILIZATION"]    = np.mean(bills) / (d["LIMIT_BAL"] + 1)
    d["AVG_PAY_STATUS"] = np.mean(statuses)
    d["MAX_PAY_DELAY"]  = max(statuses)
    d["TOTAL_BILL"]     = sum(bills)
    d["TOTAL_PAY"]      = sum(pays)
    d["PAY_RATIO"]      = sum(pays) / (sum(bills) + 1)
    return np.array([[d[f] for f in feature_names]])

def get_risk(prob):
    if prob < 0.20:
        return "LOW",       "✅ Approve",       "Low default risk. Standard credit terms apply.",          "result-low",      "#00c878"
    elif prob < 0.40:
        return "MEDIUM",    "⚠️ Review",        "Moderate risk. Request additional documentation.",         "result-medium",   "#f59e0b"
    elif prob < 0.60:
        return "HIGH",      "🔶 Caution",       "High risk. Consider reducing limit or adding collateral.", "result-high",     "#ef4444"
    else:
        return "VERY HIGH", "🚨 Decline",       "Very high default risk. Immediate review required.",       "result-veryhigh", "#b91c1c"

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-card">
  <div class="hero-title">💳 Credit Card Default Risk Predictor</div>
  <div class="hero-sub">Fill in customer details on the left → Click Predict → Instant risk assessment</div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar Inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧾 Customer Details")

    st.markdown('<div class="section-header">👤 Demographics</div>', unsafe_allow_html=True)
    LIMIT_BAL = st.number_input("Credit Limit (NT$)",    min_value=10000,  max_value=1000000, value=200000, step=10000)
    SEX       = st.selectbox("Gender",                   options=[1, 2],   format_func=lambda x: "Male" if x==1 else "Female")
    EDUCATION = st.selectbox("Education Level",          options=[1,2,3,4],format_func=lambda x: {1:"Graduate School",2:"University",3:"High School",4:"Others"}[x])
    MARRIAGE  = st.selectbox("Marital Status",           options=[1,2,3],  format_func=lambda x: {1:"Married",2:"Single",3:"Others"}[x])
    AGE       = st.number_input("Age",                   min_value=18,     max_value=100,     value=30)

    st.markdown('<div class="section-header">📅 Payment Status (last 6 months)</div>', unsafe_allow_html=True)
    st.caption("-2=No consumption, -1=Paid in full, 0=Min paid, 1–9=Months delayed")
    PAY_1 = st.slider("September (most recent)", -2, 9, 0)
    PAY_2 = st.slider("August",   -2, 9, 0)
    PAY_3 = st.slider("July",     -2, 9, 0)
    PAY_4 = st.slider("June",     -2, 9, 0)
    PAY_5 = st.slider("May",      -2, 9, 0)
    PAY_6 = st.slider("April",    -2, 9, 0)

    st.markdown('<div class="section-header">🧾 Bill Amounts (NT$)</div>', unsafe_allow_html=True)
    BILL_AMT1 = st.number_input("Bill – Sep", 0, 1000000, 50000, 1000)
    BILL_AMT2 = st.number_input("Bill – Aug", 0, 1000000, 48000, 1000)
    BILL_AMT3 = st.number_input("Bill – Jul", 0, 1000000, 45000, 1000)
    BILL_AMT4 = st.number_input("Bill – Jun", 0, 1000000, 40000, 1000)
    BILL_AMT5 = st.number_input("Bill – May", 0, 1000000, 38000, 1000)
    BILL_AMT6 = st.number_input("Bill – Apr", 0, 1000000, 35000, 1000)

    st.markdown('<div class="section-header">💸 Payment Amounts (NT$)</div>', unsafe_allow_html=True)
    PAY_AMT1 = st.number_input("Paid – Sep", 0, 1000000, 5000, 500)
    PAY_AMT2 = st.number_input("Paid – Aug", 0, 1000000, 4000, 500)
    PAY_AMT3 = st.number_input("Paid – Jul", 0, 1000000, 4000, 500)
    PAY_AMT4 = st.number_input("Paid – Jun", 0, 1000000, 3500, 500)
    PAY_AMT5 = st.number_input("Paid – May", 0, 1000000, 3000, 500)
    PAY_AMT6 = st.number_input("Paid – Apr", 0, 1000000, 3000, 500)

    predict_btn = st.button("🔍 Predict Default Risk", use_container_width=True, type="primary")

# ── Main Content ──────────────────────────────────────────────────────────────
col1, col2 = st.columns([1.4, 1])

with col1:
    if predict_btn:
        data = dict(
            LIMIT_BAL=LIMIT_BAL, SEX=SEX, EDUCATION=EDUCATION, MARRIAGE=MARRIAGE, AGE=AGE,
            PAY_1=PAY_1, PAY_2=PAY_2, PAY_3=PAY_3, PAY_4=PAY_4, PAY_5=PAY_5, PAY_6=PAY_6,
            BILL_AMT1=BILL_AMT1, BILL_AMT2=BILL_AMT2, BILL_AMT3=BILL_AMT3,
            BILL_AMT4=BILL_AMT4, BILL_AMT5=BILL_AMT5, BILL_AMT6=BILL_AMT6,
            PAY_AMT1=PAY_AMT1, PAY_AMT2=PAY_AMT2, PAY_AMT3=PAY_AMT3,
            PAY_AMT4=PAY_AMT4, PAY_AMT5=PAY_AMT5, PAY_AMT6=PAY_AMT6
        )

        X_raw    = engineer_features(data)
        X_sc     = scaler.transform(X_raw)
        pred     = int(model.predict(X_sc)[0])
        prob     = float(model.predict_proba(X_sc)[0][1])
        risk, action, advice, css_class, color = get_risk(prob)

        # Result card
        st.markdown(f"""
        <div class="result-card {css_class}">
            <div style="font-size:42px; margin-bottom:6px;">{action.split()[0]}</div>
            <div style="font-size:22px; font-weight:800; color:{color}; margin-bottom:6px;">{action.split(' ',1)[1]} — {risk} RISK</div>
            <div style="color:#94a3b8; font-size:14px;">{advice}</div>
        </div>
        """, unsafe_allow_html=True)

        # Metrics row
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val" style="color:{color};">{prob*100:.1f}%</div>
                <div class="metric-lbl">Default Probability</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val" style="color:{color};">{int(prob*100)}</div>
                <div class="metric-lbl">Risk Score (0–100)</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            verdict = "DEFAULT" if pred == 1 else "NO DEFAULT"
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val" style="color:{color}; font-size:20px;">{verdict}</div>
                <div class="metric-lbl">Model Decision</div>
            </div>""", unsafe_allow_html=True)

        # Progress bar
        st.markdown("<br>**Default Probability**", unsafe_allow_html=True)
        st.progress(prob)

        # Key factors
        st.markdown("---")
        st.markdown("#### 🔑 Key Risk Factors for this Customer")
        total_bills = BILL_AMT1+BILL_AMT2+BILL_AMT3+BILL_AMT4+BILL_AMT5+BILL_AMT6
        total_pays  = PAY_AMT1+PAY_AMT2+PAY_AMT3+PAY_AMT4+PAY_AMT5+PAY_AMT6
        util        = ((BILL_AMT1/6)/LIMIT_BAL)*100 if LIMIT_BAL > 0 else 0
        pay_ratio   = (total_pays / (total_bills+1)) * 100

        f1, f2 = st.columns(2)
        with f1:
            st.metric("Credit Utilization",  f"{util:.1f}%",    delta="High" if util > 70 else "Normal", delta_color="inverse")
            st.metric("Avg Pay Delay",        f"{np.mean([PAY_1,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6]):.1f} mo",
                      delta="Delayed" if np.mean([PAY_1,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6]) > 0 else "On time", delta_color="inverse")
        with f2:
            st.metric("Payment Ratio",        f"{pay_ratio:.1f}%", delta="Low" if pay_ratio < 20 else "Normal", delta_color="inverse")
            st.metric("Max Delay (6 months)", f"{max(PAY_1,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6)} months",
                      delta="Critical" if max(PAY_1,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6) >= 2 else "OK", delta_color="inverse")

    else:
        st.info("👈 Fill in customer details in the sidebar and click **Predict Default Risk**")
        st.markdown("""
        #### How to use this app:
        1. Enter customer **demographics** (age, education, etc.)
        2. Set **payment status** for last 6 months
        3. Enter **bill amounts** and **payment amounts**
        4. Click **Predict Default Risk**
        5. Get instant risk assessment with recommendation
        """)

with col2:
    st.markdown("#### 📊 Model Information")
    st.markdown("""
    <div class="metric-box" style="margin-bottom:10px;">
        <div style="font-size:13px; color:#64748b; margin-bottom:10px; text-align:left;">
            <strong style="color:#e2e8f0;">Model</strong><br>Gradient Boosting Classifier
        </div>
        <div style="font-size:13px; color:#64748b; margin-bottom:10px; text-align:left;">
            <strong style="color:#e2e8f0;">Training Data</strong><br>30,000 credit card clients
        </div>
        <div style="font-size:13px; color:#64748b; text-align:left;">
            <strong style="color:#e2e8f0;">Features Used</strong><br>31 (including engineered features)
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Model Performance**")
    perf = {"AUC-ROC": 0.7816, "Accuracy": 0.8175, "F1-Score": 0.4682}
    for k, v in perf.items():
        st.markdown(f"`{k}` &nbsp; **{v:.4f}**")
        st.progress(v)

    st.markdown("---")
    st.markdown("#### 🎯 Risk Level Guide")
    for level, color, desc in [
        ("LOW  < 20%",       "#00c878", "Approve — standard terms"),
        ("MEDIUM 20–40%",    "#f59e0b", "Review — request more docs"),
        ("HIGH  40–60%",     "#ef4444", "Caution — reduce limit"),
        ("VERY HIGH > 60%",  "#b91c1c", "Decline or escalate"),
    ]:
        st.markdown(f"<span style='color:{color}; font-weight:700;'>●</span> **{level}** — {desc}", unsafe_allow_html=True)
