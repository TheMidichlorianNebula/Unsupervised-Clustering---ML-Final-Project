import os
import logging

from src.data_utils import load_data, preprocess_data
from src.model_utils import evaluate_clusters, train_model, save_model

# Set up basic logging
# This will create a file called project.log automatically
logging.basicConfig(
    filename="project.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# File paths
DATA_PATH = "data/mall_customers.csv"
MODEL_PATH = "models/kmeans_model.pkl"
SCALER_PATH = "models/scaler.pkl"


def main():
    try:
        # Log start of program
        logging.info("Starting training script")

        # Load dataset
        df = load_data(DATA_PATH)
        logging.info("Dataset loaded successfully")

        # Preprocess data (feature selection + scaling)
        X_scaled, scaler, features = preprocess_data(df)
        logging.info("Data preprocessing completed")

        # Evaluate clusters (Elbow + Silhouette)
        results = evaluate_clusters(X_scaled)
        print("Cluster Evaluation Results:")
        print(results)

        # Train final model with chosen k
        model = train_model(X_scaled, n_clusters=5)
        logging.info("KMeans model trained")

        # Make sure models folder exists
        os.makedirs("models", exist_ok=True)

        # Save model and scaler
        save_model(model, scaler, MODEL_PATH, SCALER_PATH)
        logging.info("Model and scaler saved")

        print("\nTraining completed successfully.")

    except FileNotFoundError:
        # Handle missing dataset file
        logging.error("Dataset file not found")
        print("Error: dataset file not found.")

    except KeyError as e:
        # Handle missing column errors
        logging.error(f"Missing column: {e}")
        print(f"Error: missing column: {e}")

    except Exception as e:
        # Catch any unexpected errors
        logging.error(f"Unexpected error: {e}")
        print(f"Unexpected error: {e}")


# Run main function
if __name__ == "__main__":
    main()