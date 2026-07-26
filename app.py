import streamlit as st
import pandas as pd
import joblib

model = joblib.load('KNN_heart_Disease.pkl')
scaler = joblib.load('scaler_heart_Disease.pkl')
expected_columns = joblib.load('Columns_heart_Disease.pkl')


#UI
st.title("Heart Disease Prediction")
st.markdown("Please enter the following details to predict the likelihood of heart disease:")


age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["Male", "Female"])
chest_pain_type = st.selectbox("Chest Pain Type", ["Typical Angina(TA)", "Atypical Angina(ATA)", "Non-Anginal Pain(NAP)", "Asymptomatic(ASP)"])
resting_blood_pressure = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy(LVH)"])
Max_heart_rate = st.slider("Maximum Heart Rate Achieved", 60, 220, 150)   
exercise_induced_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
oldpeak = st.number_input("Oldpeak (ST depression induced by exercise relative to rest)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("Slope of the peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"])


if st.button("Predict"):
    # Create a DataFrame with the input values
    input_data = pd.DataFrame({
    "Age": [age],
    "RestingBP": [resting_blood_pressure],
    "Cholesterol": [cholesterol],
    "FastingBS": [1 if fasting_blood_sugar=="Yes" else 0],
    "MaxHR": [Max_heart_rate],
    "Oldpeak": [oldpeak],

    "Sex": [sex],
    "ChestPainType": [
        "TA" if chest_pain_type=="Typical Angina(TA)"
        else "ATA" if chest_pain_type=="Atypical Angina(ATA)"
        else "NAP" if chest_pain_type=="Non-Anginal Pain(NAP)"
        else "ASY"
    ],

    "RestingECG": [
        "Normal" if resting_ecg=="Normal"
        else "ST" if resting_ecg=="ST-T Wave Abnormality"
        else "LVH"
    ],

    "ExerciseAngina": [
        "Y" if exercise_induced_angina=="Yes"
        else "N"
    ],

    "ST_Slope": [
        "Up" if st_slope=="Upsloping"
        else "Flat"
        if st_slope=="Flat"
        else "Down"
    ]
})
    # One-hot encode like training
    input_data = pd.get_dummies(input_data)
    # Match training columns
    input_data = input_data.reindex(columns=expected_columns, fill_value=0)
    # Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # Make the prediction
    prediction = model.predict(input_data_scaled)
    probability = model.predict_proba(input_data_scaled)[:, 1]

    # Display the results
    st.subheader("Prediction Results")
    if prediction[0] == 1:
        st.error("The model predicts that the patient has heart disease.")
    else:
        st.success("The model predicts that the patient does not have heart disease.")

    st.write(f"Probability of having heart disease: {probability[0]:.2%}")