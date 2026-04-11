import logging
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.data_utils import load_data, preprocess_data
from src.model_utils import load_model, evaluate_clusters

# Set up logging
logging.basicConfig(
    filename="project.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# File paths
DATA_PATH = "data/mall_customers.csv"
MODEL_PATH = "models/kmeans_model.pkl"
SCALER_PATH = "models/scaler.pkl"

# Streamlit page setup
st.set_page_config(page_title="Customer Clustering App", layout="centered")
st.title("Customer Segmentation with K-Means")

try:
    # Load dataset
    df = load_data(DATA_PATH)

    # Load trained model and scaler
    model, scaler = load_model(MODEL_PATH, SCALER_PATH)

    # Preprocess data
    X_scaled, _, features = preprocess_data(df)

    # Predict clusters for all rows
    df["Cluster"] = model.predict(X_scaled)

    # Display dataset
    st.subheader("Clustered Data")
    st.dataframe(df)

    # Show cluster counts
    st.subheader("Cluster Counts")
    st.bar_chart(df["Cluster"].value_counts().sort_index())

    # Evaluate clusters
    st.subheader("Cluster Evaluation")
    results = evaluate_clusters(X_scaled)
    st.dataframe(results)

    # Plot elbow method
    fig, ax = plt.subplots()
    ax.plot(results["Clusters"], results["WCSS"], marker="o")
    ax.set_title("Elbow Method")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("WCSS")
    st.pyplot(fig)

    # User input for prediction
    st.subheader("Predict Cluster for New Customer")

    age = st.number_input("Age", min_value=1, max_value=100, value=30)
    income = st.number_input("Annual Income", min_value=1, max_value=200, value=50)
    spending = st.number_input("Spending Score", min_value=1, max_value=100, value=50)

    # Predict button
    if st.button("Predict"):
        # Create dataframe from user input
        new_data = pd.DataFrame([[age, income, spending]], columns=features)

        # Scale input
        new_scaled = scaler.transform(new_data)

        # Predict cluster
        prediction = model.predict(new_scaled)[0]

        # Show result
        st.success(f"Predicted Cluster: {prediction}")

        logging.info("Prediction made successfully")

except FileNotFoundError:
    # Handle missing files
    logging.error("Required file not found")
    st.error("Missing dataset or model files.")

except Exception as e:
    # Catch unexpected errors
    logging.error(f"App error: {e}")
    st.error(f"An error occurred: {e}")