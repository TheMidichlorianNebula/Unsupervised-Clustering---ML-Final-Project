import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    # Load dataset from CSV file
    df = pd.read_csv(file_path)

    # Return dataframe
    return df


def preprocess_data(df):
    # Select only the features we want for clustering
    features = ["Age", "Annual_Income", "Spending_Score"]

    # Extract those columns
    X = df[features]

    # Initialize scaler (normalizes data)
    scaler = StandardScaler()

    # Fit and transform the data (scale it)
    X_scaled = scaler.fit_transform(X)

    # Return scaled data, scaler, and feature names
    return X_scaled, scaler, features