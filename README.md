# Unsupervised Clustering Project – Mall Customer Segmentation

## Project Overview
This project is a modularized version of a Jupyter Notebook that performs unsupervised machine learning using the K-Means clustering algorithm. The goal is to group mall customers into meaningful segments based on their characteristics.

The original notebook has been converted into a structured Python project using multiple .py files. Logging, error handling, and a Streamlit web application were added to make the project more robust and production-like.

---

## Project Objectives
- Convert Jupyter Notebook code into modular Python files  
- Improve code organization and readability  
- Implement basic logging and error handling  
- Train and save a machine learning model  
- Build an interactive Streamlit application  
- Prepare the project for deployment on Streamlit Cloud  
- Publish the project on GitHub  

---

## Machine Learning Approach

This project uses K-Means Clustering, an unsupervised learning algorithm.

Steps:
1. Select relevant features:
   - Age  
   - Annual Income  
   - Spending Score  

2. Scale the data using StandardScaler  
   - Ensures all features are on the same scale  

3. Evaluate clusters using:
   - Elbow Method (WCSS)
   - Silhouette Score  

4. Train the final model using k = 5 clusters  

---

## Project Structure

unsupervised_clustering_project/

app.py                  # Streamlit app  
train_model.py          # Model training script  
requirements.txt        # Dependencies  
README.md               # Documentation  
.gitignore  

data/  
  mall_customers.csv  

models/  
  kmeans_model.pkl  
  scaler.pkl  

src/  
  __init__.py  
  data_utils.py         # Data loading + preprocessing  
  model_utils.py        # Model training + evaluation  

---

## Dataset

The dataset contains customer information used for clustering.

Columns:
- CustomerID  
- Gender  
- Age  
- Annual_Income  
- Spending_Score  

Only the following features are used for clustering:
- Age  
- Annual_Income  
- Spending_Score  

---

## Installation

Clone the repository and install dependencies:

pip install -r requirements.txt

---

## How to Run

Step 1: Train the model

python train_model.py

This will:
- Load the dataset  
- Preprocess the data  
- Evaluate cluster performance  
- Train the K-Means model  
- Save the model and scaler  

Step 2: Run the Streamlit app

streamlit run app.py

---

## Application Features

- Displays clustered dataset  
- Shows number of customers in each cluster  
- Displays cluster evaluation results  
- Visualizes Elbow Method  
- Allows prediction for new customer inputs  

---

## Logging

This project uses basic logging with Python's logging module.

- A file called project.log is automatically created  
- Logs include:
  - Script execution  
  - Model training  
  - Predictions  
  - Errors  

---

## Error Handling

Basic error handling is implemented using try/except blocks.

Handles:
- Missing dataset file  
- Missing columns in dataset  
- Model loading errors  
- Unexpected runtime errors  

---

## Deployment

To deploy on Streamlit Cloud:
1. Upload the project to GitHub  
2. Connect your repository to Streamlit Cloud  
3. Select app.py as the main file  
4. Deploy  

---

## Author

Nathaniel Paquin  
Algonquin College – CST2216 Individual Term Project