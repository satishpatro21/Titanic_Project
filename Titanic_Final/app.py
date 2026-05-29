import streamlit as st
import joblib
import numpy as np
import os

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=Source+Sans+3:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Source Sans 3', sans-serif;
}
h1, h2, h3 {
    font-family: 'Playfair Display', serif;
}
.result-box {
    padding: 1.5rem 2rem;
    border-radius: 12px;
    text-align: center;
    font-size: 1.4rem;
    font-weight: 600;
    margin-top: 1rem;
}
.survived {
    background: #d4edda;
    color: #155724;
    border: 2px solid #28a745;
}
.not-survived {
    background: #f8d7da;
    color: #721c24;
    border: 2px solid #dc3545;
}
.confidence {
    font-size: 1rem;
    font-weight: 400;
    margin-top: 0.4rem;
    opacity: 0.8;
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    if not os.path.exists("model.pkl") or not os.path.exists("scaler.pkl"):
        st.error("❌ model.pkl or scaler.pkl not found. Run `python train_model.py` first.")
        st.stop()
    model  = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🚢 Titanic Survival Predictor")
st.markdown("Enter a passenger's details to predict whether they would have survived.")
st.divider()

# ── Input Form ────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Class",
        options=[1, 2, 3],
        format_func=lambda x: f"{x}{'st' if x==1 else 'nd' if x==2 else 'rd'} Class",
    )
    sex = st.radio("Sex", ["Female", "Male"])
    age = st.slider("Age", min_value=1, max_value=80, value=28)
    fare = st.number_input("Fare Paid (£)", min_value=0.0, max_value=600.0, value=32.0, step=0.5)

with col2:
    sibsp = st.number_input("Siblings / Spouses aboard", min_value=0, max_value=8, value=0)
    parch = st.number_input("Parents / Children aboard", min_value=0, max_value=6, value=0)
    embarked = st.selectbox(
        "Port of Embarkation",
        options=["C", "Q", "S"],
        format_func=lambda x: {"C": "Cherbourg (C)", "Q": "Queenstown (Q)", "S": "Southampton (S)"}[x],
    )
    alone = st.radio("Travelling Alone?", ["No", "Yes"])

# ── Encode inputs to match training ──────────────────────────────────────────
sex_enc      = 1 if sex == "Male" else 0
embarked_enc = {"C": 0, "Q": 1, "S": 2}[embarked]
alone_enc    = 1 if alone == "Yes" else 0

# Feature order must match X.columns from training:
# pclass, sex, age, sibsp, parch, fare, embarked, alone
features = np.array([[pclass, sex_enc, age, sibsp, parch, fare, embarked_enc, alone_enc]])

# ── Predict ───────────────────────────────────────────────────────────────────
st.divider()
if st.button("⚓ Predict Survival", use_container_width=True, type="primary"):
    features_scaled = scaler.transform(features)
    prediction      = model.predict(features_scaled)[0]
    probability     = model.predict_proba(features_scaled)[0]
    confidence      = probability[prediction] * 100

    if prediction == 1:
        st.markdown(f"""
        <div class="result-box survived">
            ✅ Survived
            <div class="confidence">Confidence: {confidence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box not-survived">
            ❌ Did Not Survive
            <div class="confidence">Confidence: {confidence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Model: SVM (linear kernel) · Trained on the Seaborn Titanic dataset")
