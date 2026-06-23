"""
SmartLoan AI - End-to-End Machine Learning & Database Tutorial
=============================================================
This file contains the complete step-by-step procedure of the entire machine learning
pipeline and database storage. It is designed to be beginner-friendly, clean, and 
highly annotated so you can easily understand and explain it during your viva!

Core Concepts Explained for Viva:
---------------------------------
1. Imputation: Handling missing data. We replace missing categorical data with the 
   most frequent value (Mode) and numerical data with the middle value (Median).
2. Categorical Encoding: Machine learning models only understand numbers. We map 
   categories (e.g. Yes/No) to binary values (1/0).
3. Random Forest: An ensemble learning algorithm. Instead of relying on one Decision Tree, 
   it builds a forest of multiple Decision Trees. The final output is decided by voting.
4. Accuracy: Percentage of correct predictions out of total predictions.
5. Precision: Out of all applications predicted as 'Approved', how many were actually 'Approved'.
6. Recall: Out of all actual 'Approved' applications, how many did the model find.
7. F1 Score: The harmonic mean of Precision and Recall. Essential for imbalanced datasets.
8. Confusion Matrix: A tabular representation comparing actual vs. predicted labels.
"""

import os
import pickle
import json
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from pymongo import MongoClient

def run_entire_pipeline():
    print("======================================================================")
    print("      SMARTLOAN AI: END-TO-END PIPELINE & TUTORIAL FOR VIVA           ")
    print("======================================================================\n")

    # ======================================================================
    # STEP 1: LOAD THE DATASET
    # ======================================================================
    print("STEP 1: Loading Dataset...")
    dataset_path = os.path.join("dataset", "train_u6lujuX_CVtuZ9i.csv")
    if not os.path.exists(dataset_path):
        print(f"[Error] Dataset CSV not found at '{dataset_path}'!")
        return
        
    df = pd.read_csv(dataset_path)
    print(f"-> Successfully loaded {df.shape[0]} rows and {df.shape[1]} columns.\n")
    print("Columns present in dataset:")
    print(list(df.columns))
    print("-" * 70)

    # ======================================================================
    # STEP 2: PREPROCESSING - FILLING MISSING VALUES
    # ======================================================================
    print("\nSTEP 2: Preprocessing - Handling Missing (Null) Values")
    print("ML models cannot handle NaN/Null values. We must fill them.")
    
    # Check null values before imputing
    print("Null values before imputation:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    
    # Calculate modes and medians
    gender_mode = df['Gender'].mode()[0]               # 'Male'
    married_mode = df['Married'].mode()[0]             # 'Yes'
    dependents_mode = df['Dependents'].mode()[0]       # '0'
    self_employed_mode = df['Self_Employed'].mode()[0] # 'No'
    credit_history_mode = df['Credit_History'].mode()[0]# 1.0
    loan_amount_median = df['LoanAmount'].median()     # 128.0
    loan_term_mode = df['Loan_Amount_Term'].mode()[0]   # 360.0

    # Fill values
    df['Gender'] = df['Gender'].fillna(gender_mode)
    df['Married'] = df['Married'].fillna(married_mode)
    df['Dependents'] = df['Dependents'].fillna(dependents_mode)
    df['Self_Employed'] = df['Self_Employed'].fillna(self_employed_mode)
    df['Credit_History'] = df['Credit_History'].fillna(credit_history_mode)
    df['LoanAmount'] = df['LoanAmount'].fillna(loan_amount_median)
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(loan_term_mode)
    
    print("\n-> Imputation Complete. Total Null Values remaining:", df.isnull().sum().sum())
    print("-" * 70)

    # ======================================================================
    # STEP 3: ENCODING CATEGORICAL VARIABLES
    # ======================================================================
    print("\nSTEP 3: Encoding Categorical Variables to Numeric Format")
    print("Machine Learning algorithms require numeric inputs. We map strings to integers.")
    
    # Define mapping dictionaries
    mappings = {
        'Gender': {'Male': 1, 'Female': 0},
        'Married': {'Yes': 1, 'No': 0},
        'Dependents': {'0': 0, '1': 1, '2': 2, '3+': 3},
        'Education': {'Graduate': 1, 'Not Graduate': 0},
        'Self_Employed': {'Yes': 1, 'No': 0},
        'Property_Area': {'Rural': 0, 'Semiurban': 1, 'Urban': 2},
        'Loan_Status': {'Y': 1, 'N': 0}
    }
    
    # Map the columns
    for col, mapping in mappings.items():
        df[col] = df[col].map(mapping)
        print(f"Mapped '{col}' using rules: {mapping}")
        
    print("-" * 70)

    # ======================================================================
    # STEP 4: SEPARATE FEATURES & TARGET AND TRAIN-TEST SPLIT
    # ======================================================================
    print("\nSTEP 4: Separating Features and Split into Train & Test Sets")
    
    # Input features
    features = [
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 
        'Credit_History', 'Property_Area'
    ]
    # Target column
    target = 'Loan_Status'
    
    X = df[features]
    y = df[target]
    
    # We reserve 20% of data to test the model's accuracy on unseen information.
    # stratify=y ensures the ratio of approved to rejected remains equal in both splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training features size: {X_train.shape}")
    print(f"Testing features size: {X_test.shape}")
    print("-" * 70)

    # ======================================================================
    # STEP 5: TRAIN RANDOM FOREST CLASSIFIER
    # ======================================================================
    print("\nSTEP 5: Training the Random Forest Classifier Model")
    print("Random Forest builds 100 Decision Trees (n_estimators=100) and gets their majority vote.")
    
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    print("-> Model training complete!")
    print("-" * 70)

    # ======================================================================
    # STEP 6: EVALUATION METRICS
    # ======================================================================
    print("\nSTEP 6: Evaluating the Model's Performance")
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"1. Accuracy:  {acc:.4f} (Out of all predictions, {acc*100:.2f}% were correct)")
    print(f"2. Precision: {prec:.4f} (Out of predicted Approvals, {prec*100:.2f}% were actual Approvals)")
    print(f"3. Recall:    {rec:.4f} (Out of all actual Approvals, the model found {rec*100:.2f}%)")
    print(f"4. F1 Score:  {f1:.4f} (Harmonic average of Precision and Recall)")
    print("\n5. Confusion Matrix Table:")
    print("                   Predicted Reject    Predicted Approve")
    print(f"Actual Reject:          {cm[0][0]}                 {cm[0][1]}")
    print(f"Actual Approve:         {cm[1][0]}                 {cm[1][1]}")
    print("-" * 70)

    # ======================================================================
    # STEP 7: DUMMY PREDICTION RUN
    # ======================================================================
    print("\nSTEP 7: Making a Prediction on Sample Form Input")
    
    # Let's say a customer fills the form with these details:
    # Graduate male, married, 1 dependent, self-employed, High income, Credit History = 1
    sample_raw_input = {
        "Name": "John Doe",
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "1",
        "Education": "Graduate",
        "Self_Employed": "Yes",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150.0,
        "Loan_Amount_Term": 360.0,
        "Credit_History": 1.0,
        "Property_Area": "Semiurban"
    }
    
    # Preprocess this sample to match the model input
    # Map the textual values into integers
    sample_encoded = [[
        mappings['Gender'][sample_raw_input['Gender']],
        mappings['Married'][sample_raw_input['Married']],
        mappings['Dependents'][sample_raw_input['Dependents']],
        mappings['Education'][sample_raw_input['Education']],
        mappings['Self_Employed'][sample_raw_input['Self_Employed']],
        sample_raw_input['ApplicantIncome'],
        sample_raw_input['CoapplicantIncome'],
        sample_raw_input['LoanAmount'],
        sample_raw_input['Loan_Amount_Term'],
        sample_raw_input['Credit_History'],
        mappings['Property_Area'][sample_raw_input['Property_Area']]
    ]]
    
    # Predict status and probabilities using a pandas DataFrame to maintain feature names
    sample_df = pd.DataFrame(sample_encoded, columns=features)
    pred = model.predict(sample_df)[0]          # 1 or 0
    probs = model.predict_proba(sample_df)[0]    # [prob_reject, prob_approve]
    
    outcome = "Approved" if pred == 1 else "Rejected"
    prob_score = probs[1] if pred == 1 else probs[0]
    
    print("Applicant:", sample_raw_input["Name"])
    print(f"Model Prediction: {outcome}")
    print(f"Model Confidence: {prob_score*100:.2f}%")
    print("-" * 70)

    # ======================================================================
    # STEP 8: DATABASE STORAGE DEMONSTRATION
    # ======================================================================
    print("\nSTEP 8: Saving Prediction Result to Database")
    
    db_record = {
        "applicant_name": sample_raw_input["Name"],
        "date": "2026-06-23 12:00:00",
        "prediction": outcome,
        "probability": float(probs[1]),
        "input_data": {k: v for k, v in sample_raw_input.items() if k != "Name"}
    }
    
    # Try MongoDB first
    try:
        print("Connecting to MongoDB at mongodb://localhost:27017/...")
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=1000)
        client.admin.command('ping')
        db = client["smartloan_db"]
        col = db["predictions_viva_demo"]
        
        # Insert
        col.insert_one(db_record)
        print("-> Successfully inserted record into MongoDB (Collection: 'predictions_viva_demo')!")
        
        # Read
        retrieved = col.find_one({"applicant_name": sample_raw_input["Name"]})
        print(f"-> Successfully read from MongoDB. Applicant: {retrieved['applicant_name']}, Prediction: {retrieved['prediction']}")
        
    except Exception as e:
        print(f"[MongoDB Warning] Could not connect to MongoDB server: {e}")
        print("Demonstrating fallback to local SQLite database instead:")
        
        # Fallback to SQLite
        sqlite_db = "smartloan_viva_demo.db"
        conn = sqlite3.connect(sqlite_db)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions_demo (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                applicant_name TEXT,
                prediction TEXT,
                probability REAL
            )
        ''')
        cursor.execute('''
            INSERT INTO predictions_demo (applicant_name, prediction, probability)
            VALUES (?, ?, ?)
        ''', (db_record["applicant_name"], db_record["prediction"], db_record["probability"]))
        conn.commit()
        print(f"-> Successfully inserted record into SQLite database '{sqlite_db}'!")
        
        cursor.execute("SELECT * FROM predictions_demo ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
        print(f"-> Successfully read from SQLite. ID: {row[0]}, Name: {row[1]}, Prediction: {row[2]}, Probability: {row[3]:.4f}")
        conn.close()
        
    print("\n======================================================================")
    print("              SMARTLOAN AI PIPELINE TUTORIAL COMPLETED                ")
    print("======================================================================")

if __name__ == "__main__":
    run_entire_pipeline()
