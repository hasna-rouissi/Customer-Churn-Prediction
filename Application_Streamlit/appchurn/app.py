import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configuration de la page
st.set_page_config(
    page_title="Prédiction du Churn Client",
    page_icon="📉",
    layout="centered"
)

# CSS personnalisé
st.markdown("""
    <style>
    body {
        background-color: #f0f2f6;
        font-family: 'Segoe UI', sans-serif;
    }
    .stApp {
        background-color: #f0f2f6;
    }
    .css-18e3th9 {
        background-color: #ffffff;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
    }
    .stButton>button {
        background-color: #0066cc;
        color: white;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #005bb5;
    }
    </style>
""", unsafe_allow_html=True)

# Charger modèle et scaler
model = joblib.load("random_forest_churn.pkl")
scaler = joblib.load("scaler.pkl")
columns_ref = joblib.load("columns.pkl")

# Formulaire utilisateur
def get_user_input():
    st.title("📊 Prédiction du Churn Client")
    st.markdown("Remplissez les champs ci-dessous pour **prédire la probabilité qu’un client résilie son contrat**.")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("👤 Genre", ["Male", "Female"])
        SeniorCitizen = st.selectbox("👴 Senior Citizen", [0, 1])
        Partner = st.selectbox("💍 Partenaire", ["Yes", "No"])
        Dependents = st.selectbox("👶 A des personnes à charge ?", ["Yes", "No"])
        tenure = st.slider("📆 Ancienneté (mois)", 0, 72, 12)
        PhoneService = st.selectbox("📞 Service Téléphonique", ["Yes", "No"])
        MultipleLines = st.selectbox("📶 Lignes Multiples", ["Yes", "No", "No phone service"])
        InternetService = st.selectbox("🌐 Type d'Internet", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("🔐 Sécurité en ligne", ["Yes", "No", "No internet service"])

    with col2:
        OnlineBackup = st.selectbox("💾 Sauvegarde en ligne", ["Yes", "No", "No internet service"])
        DeviceProtection = st.selectbox("📱 Protection des appareils", ["Yes", "No", "No internet service"])
        TechSupport = st.selectbox("🛠️ Support Technique", ["Yes", "No", "No internet service"])
        StreamingTV = st.selectbox("📺 TV en streaming", ["Yes", "No", "No internet service"])
        StreamingMovies = st.selectbox("🎬 Films en streaming", ["Yes", "No", "No internet service"])
        Contract = st.selectbox("📑 Type de contrat", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("📧 Facturation sans papier", ["Yes", "No"])
        PaymentMethod = st.selectbox("💳 Méthode de paiement", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        MonthlyCharges = st.number_input("💸 Charges mensuelles", min_value=0.0, max_value=200.0, value=70.0)
        TotalCharges = st.number_input("💰 Total des charges", min_value=0.0, value=1000.0)

    data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [SeniorCitizen],
        "Partner": [Partner],
        "Dependents": [Dependents],
        "tenure": [tenure],
        "PhoneService": [PhoneService],
        "MultipleLines": [MultipleLines],
        "InternetService": [InternetService],
        "OnlineSecurity": [OnlineSecurity],
        "OnlineBackup": [OnlineBackup],
        "DeviceProtection": [DeviceProtection],
        "TechSupport": [TechSupport],
        "StreamingTV": [StreamingTV],
        "StreamingMovies": [StreamingMovies],
        "Contract": [Contract],
        "PaperlessBilling": [PaperlessBilling],
        "PaymentMethod": [PaymentMethod],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges],
    })

    return data

# Fonction prédiction
def predict(data):
    data_encoded = pd.get_dummies(data)
    missing_cols = set(columns_ref) - set(data_encoded.columns)
    for col in missing_cols:
        data_encoded[col] = 0
    data_encoded = data_encoded[columns_ref]
    data_scaled = scaler.transform(data_encoded)
    prediction = model.predict(data_scaled)[0]
    proba = model.predict_proba(data_scaled)[0][1]
    return prediction, proba

# Interface
user_input = get_user_input()

if st.button("🔍 Prédire le Churn"):
    prediction, proba = predict(user_input)
    st.subheader("📈 Résultat de la prédiction :")

    if prediction == 1:
        st.error(f"⚠️ **Ce client est susceptible de résilier.**\n\nProbabilité de churn : **{proba:.2%}**")
    else:
        st.success(f"✅ **Ce client n'est probablement pas à risque.**\n\nProbabilité de churn : **{proba:.2%}**")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: grey;'>© 2025 | Dashboard de prédiction de churn client – by <b>VotreNom</b></p>", unsafe_allow_html=True)
