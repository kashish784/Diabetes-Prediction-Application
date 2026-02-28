import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="AI Diabetes Predictor",
    page_icon="🩺",
    layout="wide"
)

# =========================================
# LOAD MODEL
# =========================================

model = joblib.load("best_diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# =========================================
# CUSTOM STYLING
# =========================================

st.markdown("""
<style>

.main-title {
    font-size:42px;
    font-weight:700;
    color:#0A66C2;
}

.sub-title{
    font-size:18px;
    color:#555;
}

.result-box{
    padding:20px;
    border-radius:10px;
    font-size:22px;
    font-weight:bold;
    text-align:center;
}

.high-risk{
    background-color:#ffdddd;
    color:#a80000;
}

.low-risk{
    background-color:#ddffdd;
    color:#006400;
}

.footer{
    text-align:center;
    margin-top:50px;
    font-size:14px;
    color:#888;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# HEADER
# =========================================

st.markdown("""
    <p style='
        text-align: center;
        font-size: 48px;
        font-weight: bold;
    '>
        🩺 AI Diabetes Risk Prediction System
    </p>
""", unsafe_allow_html=True)

st.markdown("""
<p class='sub-title'>
This intelligent healthcare application uses <b>Machine Learning</b> to estimate the likelihood of diabetes
based on patient medical indicators. Enter patient details below to receive an AI-powered prediction.
</p>
""", unsafe_allow_html=True)

st.divider()

# =========================================
# SIDEBAR
# =========================================

st.sidebar.title("ℹ️ About")

st.sidebar.write("""
This AI application predicts diabetes risk using a trained **machine learning model**.

Features used:

• Age  
• Gender  
• BMI  
• Hypertension  
• Heart Disease  
• Smoking History  
• HbA1c Level  
• Blood Glucose Level
""")

st.sidebar.info("⚠️ Educational use only. Not a medical diagnosis.")

# =========================================
# INPUT SECTION
# =========================================

st.subheader("🧾 Patient Health Information")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox("👤 Gender", ["Female","Male"])

    age = st.slider("🎂 Age",1,100,30)

    bmi = st.slider("⚖️ BMI",10.0,50.0,25.0)

    hypertension = st.selectbox("💓 Hypertension",["No","Yes"])

with col2:

    heart_disease = st.selectbox("❤️ Heart Disease",["No","Yes"])

    smoking_history = st.selectbox(
        "🚬 Smoking History",
        ["never","current","former","ever","not current","unknown"]
    )

    hba1c = st.slider("🧪 HbA1c Level",3.0,15.0,5.5)

    glucose = st.slider("🩸 Blood Glucose Level",70,300,120)

# =========================================
# ENCODING
# =========================================

gender_map = {"Female":0,"Male":1}
hypertension_map = {"No":0,"Yes":1}
heart_map = {"No":0,"Yes":1}

smoking_map = {
    "never":0,
    "current":1,
    "former":2,
    "ever":3,
    "not current":4,
    "unknown":5
}

gender = gender_map[gender]
hypertension = hypertension_map[hypertension]
heart_disease = heart_map[heart_disease]
smoking_history = smoking_map[smoking_history]

st.divider()

# =========================================
# PREDICTION
# =========================================

if st.button("🔍 Predict Diabetes Risk"):

    input_data = pd.DataFrame({
        "gender":[gender],
        "age":[age],
        "hypertension":[hypertension],
        "heart_disease":[heart_disease],
        "smoking_history":[smoking_history],
        "bmi":[bmi],
        "HbA1c_level":[hba1c],
        "blood_glucose_level":[glucose]
    })

    scaled = scaler.transform(input_data)

    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:

        st.markdown(
            "<div class='result-box high-risk'>⚠️ High Risk of Diabetes Detected</div>",
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            "<div class='result-box low-risk'>✅ Low Risk of Diabetes</div>",
            unsafe_allow_html=True
        )

    st.write(f"### 🧠 Probability of Diabetes: **{probability*100:.2f}%**")

# =========================================
# RISK INTERPRETATION
# =========================================

    st.subheader("📈 Risk Interpretation")

    if probability < 0.30:
        st.success("Very Low Risk — The patient's indicators suggest low diabetes likelihood.")

    elif probability < 0.60:
        st.warning("Moderate Risk — Some health indicators show potential diabetes risk.")

    else:
        st.error("High Risk — Medical consultation is recommended.")

# =========================================
# RISK GRAPH
# =========================================

    st.subheader("📊 Diabetes Risk Probability")

    risk = probability * 100
    safe = 100 - risk

    fig, ax = plt.subplots(figsize=(6, 4))

    labels = ["Diabetes Risk","No Diabetes"]
    values = [risk,safe]

    ax.bar(labels,values)

    ax.set_ylabel("Probability (%)")
    ax.set_title("Predicted Risk Distribution")

    for i,v in enumerate(values):
        ax.text(i,v+1,f"{v:.1f}%",ha='center')

    st.pyplot(fig)

# =========================================
# FEATURE IMPORTANCE GRAPH
# =========================================

    st.subheader("📊 Model Feature Importance")

    try:

        importances = model.feature_importances_

        features = [
            "Gender",
            "Age",
            "Hypertension",
            "Heart Disease",
            "Smoking History",
            "BMI",
            "HbA1c",
            "Blood Glucose"
        ]

        importance_df = pd.DataFrame({
            "Feature":features,
            "Importance":importances
        }).sort_values(by="Importance",ascending=False)

        fig2, ax2 = plt.subplots(figsize=(6, 4))

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            palette="viridis",
            ax=ax2
        )

        ax2.set_title("Feature Importance in Diabetes Prediction")

        st.pyplot(fig2)

    except:
        st.info("Feature importance available when Random Forest model is used.")

# =========================================
# HEALTH RECOMMENDATIONS
# =========================================

    st.subheader("💡 Health Recommendations")

    st.write("""
    Based on the prediction outcome, the following steps may help reduce diabetes risk:

    🥗 Maintain a balanced diet  
    🏃 Exercise regularly  
    ⚖️ Maintain healthy body weight  
    🚭 Avoid smoking  
    🧪 Monitor glucose levels regularly  
    👨‍⚕️ Seek professional healthcare advice
    """)

# =========================================
# INPUT DATA SUMMARY
# =========================================

    st.subheader("📋 Patient Data Summary")

    st.dataframe(input_data)

# =========================================
# FOOTER
# =========================================

st.markdown("""
<div class='footer'>
🤖 AI Healthcare Project | Machine Learning Based Diabetes Risk Prediction  
Developed for Academic Coursework
</div>
""", unsafe_allow_html=True)