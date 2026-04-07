import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_clusters(X_scaled):
    # Store results for different cluster values
    results = []

    # Try different numbers of clusters (k)
    for k in range(2, 7):
        # Create KMeans model
        model = KMeans(n_clusters=k, random_state=42, n_init=10)

        # Fit model and get cluster labels
        labels = model.fit_predict(X_scaled)

        # WCSS (within-cluster sum of squares)
        inertia = model.inertia_

        # Silhouette score (cluster quality)
        sil_score = silhouette_score(X_scaled, labels)

        # Save results
        results.append({
            "Clusters": k,
            "WCSS": inertia,
            "Silhouette Score": sil_score
        })

    # Convert results to DataFrame
    return pd.DataFrame(results)


def train_model(X_scaled, n_clusters=5):
    # Create KMeans model with chosen number of clusters
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    # Train model
    model.fit(X_scaled)

    # Return trained model
    return model


def save_model(model, scaler, model_path, scaler_path):
    # Save trained model to file
    joblib.dump(model, model_path)

    # Save scaler to file
    joblib.dump(scaler, scaler_path)


def load_model(model_path, scaler_path):
    # Load trained model from file
    model = joblib.load(model_path)

    # Load scaler from file
    scaler = joblib.load(scaler_path)

    # Return both
    return model, scaler