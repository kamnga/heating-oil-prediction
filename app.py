import streamlit as st
import pandas as pd
import joblib

model = joblib.load("heating_oil_model.pkl")
metrics = joblib.load("model_metrics.pkl")

st.title("Heating Oil Prediction App")
st.write("This app estimates the annual heating oil usage for a customer of XYZ Company "
         "based on their home's characteristics.")

# ---- The model ----
st.header("The Regression Model")
coef_df = pd.DataFrame({
    "Variable": ["Intercept", "Insulation_Rating", "Outdoor_Temp", "Home_Age", "Home_Size"],
    "Coefficient": [model.intercept_] + list(model.coef_),
})
st.subheader("Coefficients")
st.dataframe(coef_df)

st.info(
    """
    **How to read the coefficients**
    - Insulation_Rating - each one-point increase raises predicted oil usage by about 3.9 units.
    - Outdoor_Temp - each degree warmer lowers predicted usage by about 0.9 units.
    - Home_Age - each year older raises predicted usage by about 1.9 units.
    - Home_Size - each extra square foot raises predicted usage by about 0.004 units.

    The biggest driver is Insulation_Rating.   <-- EDIT: confirm against your own coefficients
    """
)

# ---- Performance ----
st.subheader("Model Performance")
c1, c2, c3 = st.columns(3)
c1.metric("R squared", f"{metrics['R2']:.3f}")
c2.metric("RMSE", f"{metrics['RMSE']:.2f}")
c3.metric("MAE", f"{metrics['MAE']:.2f}")
st.info(
    f"""
    **Model quality**
    - R squared = {metrics['R2']:.3f}: the model explains about {metrics['R2']*100:.1f}% of the variation in oil usage.
    - RMSE = {metrics['RMSE']:.2f}: predictions are typically off by about this many units (penalizes big misses).
    - MAE = {metrics['MAE']:.2f}: the average miss is about this many units.
    """
)

# ---- Prediction ----
st.subheader("Predict usage for one customer")
insulation_rating = st.slider("Insulation Rating", 1, 10, 5)
outdoor_temp = st.slider("Average Outdoor Temperature", 0, 80, 40)
home_age = st.number_input("Home Age (years)", 0, 100, 20)
home_size = st.number_input("Home Size (sq ft)", 500, 10000, 2000)

prediction = None
if st.button("Predict"):
    input_df = pd.DataFrame({
        "Insulation_Rating": [insulation_rating],
        "Outdoor_Temp": [outdoor_temp],
        "Home_Age": [home_age],
        "Home_Size": [home_size],
    })
    prediction = float(model.predict(input_df)[0])
    st.success(f"Predicted Heating Oil Usage: {prediction:.1f} units")

# ---- Validation chart ----
st.subheader("Actual vs Predicted (test set)")
validation = pd.read_csv("model_validation.csv")
st.scatter_chart(validation, x="Actual", y="Predicted")
