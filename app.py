import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(page_title="Predictive Maintenance AI", page_icon="⚙️", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_pm_model.pkl")
    pt = joblib.load("power_transformer.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, pt, scaler

st.title("⚙️ Predictive Maintenance Failure Classifier")
st.markdown("Enter real-time machine sensor readings below to predict failure probability.")

try:
    model, pt, scaler = load_artifacts()
except FileNotFoundError:
    st.error("Model artifacts not found. Please run the Jupyter Notebook cells first to generate `.pkl` files.")
    st.stop()

with st.form("sensor_form"):
    col1, col2 = st.columns(2)
    with col1:
        machine_type = st.selectbox("Machine Quality Type", options=["L (Low)", "M (Medium)", "H (High)"])
        air_temp = st.number_input("Air Temperature [K]", min_value=290.0, max_value=315.0, value=300.0, step=0.1)
        process_temp = st.number_input("Process Temperature [K]", min_value=300.0, max_value=325.0, value=310.0, step=0.1)
    with col2:
        rpm = st.number_input("Rotational Speed [rpm]", min_value=1000, max_value=3000, value=1500, step=10)
        torque = st.number_input("Torque [Nm]", min_value=1.0, max_value=90.0, value=40.0, step=0.5)
        tool_wear = st.number_input("Tool Wear [min]", min_value=0, max_value=300, value=100, step=1)

    submitted = st.form_submit_button("Predict Machine Status", use_container_width=True)

if submitted:
    type_encoded = {"L (Low)": 0, "M (Medium)": 1, "H (High)": 2}[machine_type]
    power_w = torque * (rpm * 2 * np.pi / 60)
    temp_diff = process_temp - air_temp
    overstrain = torque * tool_wear

    input_df = pd.DataFrame([{
        "Type": type_encoded,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Power [W]": power_w,
        "Temp_Diff [K]": temp_diff,
        "Overstrain [Nm*min]": overstrain
    }])

    input_scaled = scaler.transform(pt.transform(input_df))
    prediction = model.predict(input_scaled)[0]
    prob_failure = model.predict_proba(input_scaled)[0][1]

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Computed Power", f"{power_w:.1f} W")
    c2.metric("Temp Differential", f"{temp_diff:.2f} K")
    c3.metric("Overstrain Index", f"{overstrain:.0f} Nm·min")

    if prediction == 1:
        st.error(f"🚨 **HIGH FAILURE RISK DETECTED** (Failure Probability: **{prob_failure*100:.1f}%**)")
        st.write("Recommended Action: Schedule immediate inspection of spindle torque load and tool wear.")
    else:
        st.success(f"✅ **NORMAL OPERATION** (Failure Probability: **{prob_failure*100:.1f}%**)")