import io
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "customer_churn_model.pkl"
ENCODERS_PATH = BASE_DIR / "encoders.pkl"
DATASET_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Styling (clean, vibrant, high-contrast single-page portfolio look)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Minimal dashboard theme: soft grey, white, navy and muted teal */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: #F5F7FA !important;
            color: #243447 !important;
        }
        [data-testid="stHeader"] {
            background: #F5F7FA !important;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 900px;
        }
        #MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }

        /* Simple navy hero with a restrained teal accent */
        .hero {
            background: #243B53;
            padding: 1.8rem 2rem;
            border-radius: 14px;
            text-align: center;
            color: #FFFFFF;
            margin-bottom: 1.2rem;
            border-bottom: 4px solid #397D7A;
            box-shadow: 0 5px 18px rgba(36, 52, 71, 0.08);
        }
        .hero-badge {
            display: inline-block;
            background: #EAF1F2;
            color: #315E60;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.3rem 0.8rem;
            border-radius: 6px;
            margin-bottom: 0.7rem;
        }
        .hero-title {
            margin: 0;
            font-size: 2rem;
            font-weight: 750;
            color: #FFFFFF;
            line-height: 1.2;
        }
        .hero-sub {
            margin: 0.45rem auto 0;
            font-size: 0.95rem;
            color: #E3EAF0;
            max-width: 560px;
        }

        .mode-bar {
            padding: 0.8rem 1rem;
            border-radius: 9px;
            font-size: 0.86rem;
            margin-bottom: 1rem;
        }
        .mode-live {
            background: #EAF4EE;
            border: 1px solid #C9DFD0;
            color: #285B40;
        }
        .mode-preview {
            background: #FFF7E8;
            border: 1px solid #EADBB8;
            color: #75551E;
        }

        [data-testid="stForm"] {
            background: #FFFFFF !important;
            border: 1px solid #DCE3E8 !important;
            border-radius: 14px !important;
            padding: 1.4rem 1.5rem !important;
            box-shadow: 0 4px 16px rgba(36, 52, 71, 0.05) !important;
        }
        .section-tag {
            font-size: 0.76rem;
            font-weight: 750;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #397D7A;
            margin: 0.15rem 0 0.65rem;
        }

        /* Labels and values: dark text on white controls */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stForm"] label,
        [data-testid="stExpander"] label {
            color: #243447 !important;
            font-weight: 600 !important;
        }
        [data-testid="stNumberInput"] input,
        [data-baseweb="input"] input {
            background: #FFFFFF !important;
            color: #243447 !important;
            -webkit-text-fill-color: #243447 !important;
            border: 1px solid #C9D3DC !important;
            border-radius: 8px !important;
        }
        [data-baseweb="select"] > div {
            background: #FFFFFF !important;
            border: 1px solid #C9D3DC !important;
            border-radius: 8px !important;
        }
        [data-baseweb="select"] *,
        [data-baseweb="popover"] *,
        [role="listbox"] *,
        [role="option"] {
            color: #243447 !important;
            -webkit-text-fill-color: #243447 !important;
        }
        [data-baseweb="popover"],
        [role="listbox"],
        [role="option"] {
            background: #FFFFFF !important;
        }
        [role="option"]:hover {
            background: #EAF1F2 !important;
        }
        [data-testid="stNumberInput"] button {
            background: #EEF2F5 !important;
            color: #34495E !important;
            border-color: #C9D3DC !important;
        }

        [data-testid="stExpander"] {
            background: #FFFFFF !important;
            border: 1px solid #DCE3E8 !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: #315E60 !important;
            font-weight: 650 !important;
        }

        [data-testid="stFileUploaderDropzone"] {
            background: #F8FAFC !important;
            border: 1px dashed #AABBC5 !important;
            border-radius: 9px !important;
            color: #34495E !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #EAF1F2 !important;
            color: #315E60 !important;
            border: 1px solid #D2E0E1 !important;
        }

        div.stFormSubmitButton > button,
        div.stButton > button[kind="primary"] {
            background: #397D7A !important;
            color: #FFFFFF !important;
            border: 1px solid #397D7A !important;
            font-weight: 650 !important;
            font-size: 0.96rem !important;
            padding: 0.65rem 1.15rem !important;
            border-radius: 8px !important;
            box-shadow: none !important;
        }
        div.stFormSubmitButton > button:hover,
        div.stButton > button[kind="primary"]:hover {
            background: #2F6967 !important;
            border-color: #2F6967 !important;
        }

        .result-card {
            border-radius: 12px;
            padding: 1.3rem 1.45rem;
            margin-top: 1.2rem;
            box-shadow: 0 4px 14px rgba(36, 52, 71, 0.05);
        }
        .result-churn {
            background: #FFF5F3;
            border: 1px solid #EBD0CB;
            border-left: 5px solid #B85C50;
            color: #713D37;
        }
        .result-stay {
            background: #EFF7F1;
            border: 1px solid #CDE2D3;
            border-left: 5px solid #4D8764;
            color: #28563E;
        }
        .result-kicker {
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.85;
        }
        .result-main {
            font-size: 1.75rem;
            font-weight: 750;
            margin: 0.2rem 0;
            line-height: 1.2;
            color: inherit;
        }
        .result-desc {
            font-size: 0.94rem;
            margin: 0;
            color: inherit;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            background: rgba(36, 52, 71, 0.12);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.85rem;
        }
        .prob-fill-churn {
            height: 100%;
            background: #B85C50;
            border-radius: 999px;
        }
        .prob-fill-stay {
            height: 100%;
            background: #4D8764;
            border-radius: 999px;
        }

        .kpi-row {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.8rem;
            margin-top: 0.95rem;
        }
        .kpi-box {
            background: #FFFFFF;
            border: 1px solid #DCE3E8;
            border-radius: 10px;
            padding: 0.85rem;
            text-align: center;
        }
        .kpi-box .label {
            font-size: 0.71rem;
            color: #687987;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-weight: 700;
        }
        .kpi-box .val {
            font-size: 1.22rem;
            color: #315E60;
            font-weight: 750;
            margin-top: 0.15rem;
        }
        .tip-box {
            background: #EAF1F2;
            border: 1px solid #D5E1E3;
            color: #344F57;
            border-radius: 9px;
            padding: 0.8rem 1rem;
            font-size: 0.88rem;
            margin-top: 0.9rem;
        }
        .footer-note {
            text-align: center;
            color: #71808C;
            font-size: 0.79rem;
            margin-top: 1.8rem;
        }
        @media (max-width: 640px) {
            .kpi-row { grid-template-columns: 1fr; }
            .hero { padding: 1.4rem 1rem; }
            .hero-title { font-size: 1.65rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Artifact Loading & Optional Notebook-Faithful Training
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts(m_mtime: float, e_mtime: float):
    del m_mtime, e_mtime
    if not MODEL_PATH.exists() or not ENCODERS_PATH.exists():
        return None, None, None
    try:
        with MODEL_PATH.open("rb") as f:
            model_data = pickle.load(f)
        with ENCODERS_PATH.open("rb") as f:
            encoders = pickle.load(f)
        return model_data["model"], model_data["features_names"], encoders
    except Exception:
        return None, None, None


def train_from_csv(csv_source: Path | io.BytesIO) -> float:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    df = pd.read_csv(csv_source)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    df["TotalCharges"] = df["TotalCharges"].replace({" ": "0.0"})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    encoders = {}
    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X, y = df.drop(columns=["Churn"]), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    try:
        # pyrefly: ignore[missing-import]
        from imblearn.over_sampling import SMOTE
        X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    except ImportError:
        pass

    rfc = RandomForestClassifier(random_state=42)
    rfc.fit(X_train, y_train)
    acc = float(accuracy_score(y_test, rfc.predict(X_test)))

    with ENCODERS_PATH.open("wb") as f:
        pickle.dump(encoders, f)
    with MODEL_PATH.open("wb") as f:
        pickle.dump({"model": rfc, "features_names": X.columns.tolist()}, f)

    st.cache_resource.clear()
    return acc


def estimate_preview_probability(
    tenure: int,
    monthly: float,
    total: float,
    senior: int,
    partner: str,
    dependents: str,
    contract: str,
) -> float:
    """Simple transparent heuristic ONLY when .pkl files are missing (Preview Mode)."""
    score = 0.0
    score += 0.9 if tenure < 6 else (0.45 if tenure < 18 else (-0.5 if tenure > 36 else -0.15))
    score += 0.55 if monthly > 80 else (0.2 if monthly > 60 else -0.25)
    score += 0.35 if senior == 1 else -0.08
    score += -0.28 if partner == "Yes" else 0.12
    score += -0.28 if dependents == "Yes" else 0.10
    score += 0.55 if contract == "Month-to-month" else (-0.45 if contract == "One year" else -0.9)
    if total > 2500:
        score -= 0.2
    prob = 1.0 / (1.0 + pow(2.718281828, -score))
    return float(max(0.03, min(0.97, prob)))


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
m_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
e_mtime = ENCODERS_PATH.stat().st_mtime if ENCODERS_PATH.exists() else 0.0
model, feature_names, encoders = load_artifacts(m_mtime, e_mtime)
is_live_model = model is not None

st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">ML Project • Random Forest</div>
        <div class="hero-title">📊 Customer Churn Predictor</div>
        <p class="hero-sub">Enter a customer profile below to instantly estimate churn risk and retention priority.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
        "<div class='mode-bar mode-live'><span><strong>● Live Model Active</strong> — using saved Random Forest (<code>customer_churn_model.pkl</code>)</span></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Single-Page Input Form (6 Core Inputs)
# ---------------------------------------------------------------------------
with st.form("churn_form"):
    st.markdown("<div class='section-tag'>Customer Details</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, step=1)
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=50.0, step=1.0, format="%.2f")
        total = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=600.0, step=10.0, format="%.2f")

    with col2:
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    st.markdown("<div class='section-tag'>Plan & Billing Details</div>", unsafe_allow_html=True)
    contract_col, internet_col, payment_col = st.columns(3)
    with contract_col:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    with internet_col:
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    with payment_col:
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )

    submitted = st.form_submit_button("Predict Churn", width="stretch")

# ---------------------------------------------------------------------------
# Prediction Output
# ---------------------------------------------------------------------------
if submitted:
    if is_live_model:
        input_data = {
            "gender": "Female",
            "SeniorCitizen": int(senior),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": internet,
            "OnlineSecurity": "No" if internet != "No" else "No internet service",
            "OnlineBackup": "No" if internet != "No" else "No internet service",
            "DeviceProtection": "No" if internet != "No" else "No internet service",
            "TechSupport": "No" if internet != "No" else "No internet service",
            "StreamingTV": "No" if internet != "No" else "No internet service",
            "StreamingMovies": "No" if internet != "No" else "No internet service",
            "Contract": contract,
            "PaperlessBilling": "Yes",
            "PaymentMethod": payment,
            "MonthlyCharges": float(monthly),
            "TotalCharges": float(total),
        }
        df = pd.DataFrame([input_data])[feature_names]
        for col, encoder in encoders.items():
            df[col] = encoder.transform(df[col])
        prediction = int(model.predict(df)[0])
        prob_churn = float(model.predict_proba(df)[0][1])
        source_label = "Random Forest Model"
    else:
        prob_churn = estimate_preview_probability(int(tenure), float(monthly), float(total), int(senior), partner, dependents, contract)
        prediction = 1 if prob_churn >= 0.5 else 0
        source_label = "Preview Heuristic (no .pkl loaded)"

    prob_stay = 1.0 - prob_churn
    pct_churn = prob_churn * 100
    pct_stay = prob_stay * 100
    avg_monthly = total / tenure if tenure > 0 else monthly
    risk_band = "High Risk" if prob_churn >= 0.65 else ("Moderate Risk" if prob_churn >= 0.35 else "Low Risk")

    if prediction == 1:
        st.markdown(
            f"""
            <div class="result-card result-churn">
                <div class="result-kicker">{source_label} • {risk_band}</div>
                <div class="result-main">⚠️ Likely to Churn</div>
                <p class="result-desc"><strong>{pct_churn:.1f}%</strong> churn probability &nbsp;•&nbsp; {pct_stay:.1f}% stay probability</p>
                <div class="prob-track"><div class="prob-fill-churn" style="width:{pct_churn:.1f}%"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tip = "Retention tip: Consider offering a discounted 1-year contract or loyalty credit to reduce churn risk."
    else:
        st.markdown(
            f"""
            <div class="result-card result-stay">
                <div class="result-kicker">{source_label} • {risk_band}</div>
                <div class="result-main">✅ Likely to Stay</div>
                <p class="result-desc"><strong>{pct_stay:.1f}%</strong> stay probability &nbsp;•&nbsp; {pct_churn:.1f}% churn probability</p>
                <div class="prob-track"><div class="prob-fill-stay" style="width:{pct_stay:.1f}%"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tip = "Retention tip: Healthy profile. Maintain engagement with proactive support or bundled add-ons."

    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-box"><div class="label">Tenure</div><div class="val">{int(tenure)} mo</div></div>
            <div class="kpi-box"><div class="label">Monthly Bill</div><div class="val">${monthly:,.2f}</div></div>
            <div class="kpi-box"><div class="label">Avg / Month</div><div class="val">${avg_monthly:,.2f}</div></div>
        </div>
        <div class="tip-box">💡 {tip}</div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Compact Model Setup Expander (keeps main page super clean)
# ---------------------------------------------------------------------------
with st.expander("Train or Load the Real Random Forest Model (.pkl)"):
    st.caption(
        "Upload `WA_Fn-UseC_-Telco-Customer-Churn.csv` (or place it in this folder) to generate "
        "`customer_churn_model.pkl` and `encoders.pkl` using the notebook's pipeline."
    )
    csv_file = st.file_uploader("Upload Telco Churn CSV", type=["csv"], label_visibility="collapsed")
    ready = csv_file is not None or DATASET_PATH.exists()
    if st.button("Train & Save Model", type="primary", disabled=not ready):
        with st.spinner("Training Random Forest..."):
            try:
                src = io.BytesIO(csv_file.getvalue()) if csv_file is not None else DATASET_PATH
                acc = train_from_csv(src)
                st.success(f"Model saved! Test accuracy: {acc * 100:.2f}%. Reloading...")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")

st.markdown("<div class='footer-note'>Customer Churn Prediction • Semester 3 B.Tech CSE Project</div>", unsafe_allow_html=True)
