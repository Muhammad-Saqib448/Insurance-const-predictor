import streamlit as st
import pandas as pd
import joblib

# 1. Page Config
st.set_page_config(
    page_title="HealthCalc | Insurance Predictor",
    page_icon="🏥",
    layout="centered"
)

# Load model
try:
    model = joblib.load('insurance_model_poly.pkl')
except FileNotFoundError:
    st.error("Model file not found. Please ensure 'insurance_model_poly.pkl' is in the same directory.")
    st.stop()

# Styles
st.markdown("""
    <style>
    .stButton>button { width: 100%; border-radius: 5px; }
    </style>
""", unsafe_allow_html=True)

st.title("🏥 HealthCalc Insurance Predictor")
st.write("Adjust the values in the sidebar and click 'Calculate'.")
st.write("---")

# --- THE FIX: USE A FORM ---
# We wrap the inputs in a form. The app won't reload until the button is pressed.
with st.sidebar.form(key='insurance_form'):
    st.header("Patient Details")
    
    # Inputs
    age = st.slider('Age', 18, 100, 30)
    sex = st.radio('Sex', ('male', 'female'))
    children = st.selectbox('Dependents', [0, 1, 2, 3, 4, 5])
    
    st.markdown("---")
    
    bmi = st.slider('BMI', 15.0, 55.0, 25.0)
    smoker = st.radio('Smoker?', ('yes', 'no'))
    region = st.selectbox('Region', ('southwest', 'southeast', 'northwest', 'northeast'))
    
    # The Submit Button
    submit_button = st.form_submit_button(label='Calculate Premium')

# --- LOGIC AFTER SUBMISSION ---
if submit_button:
    # 1. Prepare Data
    input_data = {
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region
    }
    input_df = pd.DataFrame(input_data, index=[0])

    # 2. Display Layout
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Summary")
        st.write(input_df)
        if smoker == 'yes' and bmi > 30:
            st.error("⚠️ High Risk: Smoking + Obesity")

    with col2:
        st.subheader("Prediction")
        prediction = model.predict(input_df)
        cost = prediction[0]
        
        if cost > 15000:
            st.metric("Annual Cost", f"${cost:,.2f}", "- High Risk", delta_color="inverse")
        else:
            st.metric("Annual Cost", f"${cost:,.2f}", "Standard", delta_color="normal")
else:
    st.info("Please use the sidebar to enter details and click Calculate.")