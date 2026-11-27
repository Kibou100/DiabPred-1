import joblib
import pandas as pd
import streamlit as st

from train import FEATURES, MODEL_PATH, ZERO_MEANS_MISSING, train


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        train()
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Diabetes Risk", page_icon="🩺")
st.title("Diabetes Risk Calculator")
st.caption("Enter 0 for Glucose, Blood Pressure, Skin Thickness, Insulin or BMI if unknown.")

model = load_model()

col1, col2 = st.columns(2)
values = {
    "Pregnancies": col1.number_input("Pregnancies", 0, 20, 1),
    "Glucose": col1.number_input("Glucose (mg/dL)", 0, 300, 120),
    "BloodPressure": col1.number_input("Blood pressure (mm Hg)", 0, 200, 70),
    "SkinThickness": col1.number_input("Skin thickness (mm)", 0, 100, 20),
    "Insulin": col2.number_input("Insulin (mu U/ml)", 0, 900, 80),
    "BMI": col2.number_input("BMI", 0.0, 70.0, 28.0, step=0.1),
    "DiabetesPedigreeFunction": col2.number_input(
        "Diabetes pedigree function", 0.0, 2.5, 0.4, step=0.01
    ),
    "Age": col2.number_input("Age", 1, 120, 30),
}

if st.button("Predict", type="primary"):
    row = pd.DataFrame([values])[FEATURES]
    row[ZERO_MEANS_MISSING] = row[ZERO_MEANS_MISSING].replace(0, float("nan"))
    risk = model.predict_proba(row)[0, 1]

    st.metric("Estimated risk", f"{risk:.0%}")
    if risk >= 0.5:
        st.error("High risk")
    else:
        st.success("Low risk")

st.caption("Educational project only. Not medical advice. See a doctor for a real diagnosis.")
