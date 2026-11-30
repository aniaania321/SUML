import streamlit as st
from predict import predict

st.set_page_config(
    page_title="Iris Species Predictor",
    layout="centered"
)

st.title("Iris Species Predictor 2")

st.write("Enter the measurements of an iris flower to predict which of the three Iris species it belongs to.")

st.divider()

st.subheader("Flower Measurements")

st.write("Enter all measurements in centimeters (cm).")

sepal_length = st.number_input(
    "Sepal length",
    min_value=0.0,
    step=0.1,
    format="%.1f"
)

sepal_width = st.number_input(
    "Sepal width",
    min_value=0.0,
    step=0.1,
    format="%.1f"
)

petal_length = st.number_input(
    "Petal length",
    min_value=0.0,
    step=0.1,
    format="%.1f"
)

petal_width = st.number_input(
    "Petal width",
    min_value=0.0,
    step=0.1,
    format="%.1f"
)

st.divider()

if st.button("Predict", type="primary", use_container_width=True):
    features = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]
    species = predict(features)
    st.success(f"Predicted species: {species}")
