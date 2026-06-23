import os
import pickle
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_loan_model():
    print("--- Starting SmartLoan AI Model Training ---")
    
    # 1. LOAD DATASET
    # Check if the training dataset exists
    data_path = os.path.join("dataset", "train_u6lujuX_CVtuZ9i.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please place it there.")
        
    df = pd.read_csv(data_path)
    print(f"Dataset successfully loaded. Shape: {df.shape}")
    
    # 2. DATA PREPROCESSING & HANDLING MISSING VALUES
    # We define default imputation values based on the training dataset:
    # Categorical columns get their mode (most common value)
    # Numerical columns get their median (middle value)
    imputation_values = {
        'Gender': str(df['Gender'].mode()[0]),             # Mode: 'Male'
        'Married': str(df['Married'].mode()[0]),           # Mode: 'Yes'
        'Dependents': str(df['Dependents'].mode()[0]),     # Mode: '0'
        'Self_Employed': str(df['Self_Employed'].mode()[0]),# Mode: 'No'
        'Credit_History': float(df['Credit_History'].mode()[0]), # Mode: 1.0
        'LoanAmount': float(df['LoanAmount'].median()),     # Median: 128.0
        'Loan_Amount_Term': float(df['Loan_Amount_Term'].mode()[0]) # Mode: 360.0
    }
    
    print("\nImputing missing values using Mode / Median:")
    for col, val in imputation_values.items():
        missing_before = df[col].isnull().sum()
        df[col] = df[col].fillna(val)
        missing_after = df[col].isnull().sum()
        print(f" - Column '{col}': Imputed missing values (value: {val}). Missing: {missing_before} -> {missing_after}")

    # 3. ENCODE CATEGORICAL VARIABLES
    # To keep it beginner-friendly, we manually map categories to numbers.
    # This avoids complex pipelines and is very easy to explain in a viva.
    feature_mappings = {
        'Gender': {'Male': 1, 'Female': 0},
        'Married': {'Yes': 1, 'No': 0},
        'Dependents': {'0': 0, '1': 1, '2': 2, '3+': 3},
        'Education': {'Graduate': 1, 'Not Graduate': 0},
        'Self_Employed': {'Yes': 1, 'No': 0},
        'Property_Area': {'Rural': 0, 'Semiurban': 1, 'Urban': 2},
        'Loan_Status': {'Y': 1, 'N': 0}
    }
    
    print("\nEncoding categorical columns manually:")
    for col, mapping in feature_mappings.items():
        df[col] = df[col].map(mapping)
        print(f" - Encoded '{col}' using mapping: {mapping}")
        
    # 4. DEFINE FEATURES AND TARGET
    # Loan_ID is a unique identifier and does not help predict loan approval, so we exclude it.
    features = [
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 
        'Credit_History', 'Property_Area'
    ]
    target = 'Loan_Status'
    
    X = df[features]
    y = df[target]
    
    # 5. TRAIN-TEST SPLIT
    # We use 80% of data for training and 20% for testing to evaluate model performance
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\nData split into training ({len(X_train)} samples) and testing ({len(X_test)} samples)")
    
    # 6. TRAIN RANDOM FOREST CLASSIFIER
    # Random Forest is an ensemble of decision trees. It reduces overfitting and provides stable predictions.
    print("\nTraining Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    print("Model training complete.")
    
    # 7. EVALUATE THE MODEL
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist() # Convert to list for JSON serialization
    
    print("\n--- MODEL PERFORMANCE METRICS ---")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1 Score:  {f1:.4f} ({f1 * 100:.2f}%)")
    print("Confusion Matrix:")
    print(f"   True Negative (Actual Reject, Predicted Reject): {cm[0][0]}")
    print(f"   False Positive (Actual Reject, Predicted Approve): {cm[0][1]}")
    print(f"   False Negative (Actual Approve, Predicted Reject): {cm[1][0]}")
    print(f"   True Positive (Actual Approve, Predicted Approve): {cm[1][1]}")
    
    # 8. SAVE THE MODEL AND METADATA
    # Ensure ml_model directory exists
    os.makedirs("ml_model", exist_ok=True)
    
    # Save the scikit-learn model using Pickle
    model_path = os.path.join("ml_model", "loan_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel serialized and saved successfully to: {model_path}")
    
    # Save the preprocessing parameters and metrics in JSON format
    metadata = {
        "metrics": {
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "confusion_matrix": cm
        },
        "imputation_values": imputation_values,
        "feature_mappings": feature_mappings,
        "features": features
    }
    
    metadata_path = os.path.join("ml_model", "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Model metadata and preprocessor rules saved successfully to: {metadata_path}")
    print("--- Training Pipeline Finished ---\n")

if __name__ == "__main__":
    train_loan_model()
