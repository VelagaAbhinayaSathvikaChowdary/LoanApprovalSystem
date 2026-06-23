import os
import pickle
import json
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for
from utilities.db_helper import DatabaseHelper

app = Flask(__name__)

# Initialize the Database Helper (will connect to MongoDB or fallback to SQLite)
db_helper = DatabaseHelper()

# Paths for ML model artifacts
MODEL_PATH = os.path.join("ml_model", "loan_model.pkl")
METADATA_PATH = os.path.join("ml_model", "model_metadata.json")

# Global variables for model and metadata
model = None
metadata = None

def load_ml_model():
    """Loads the serialized model and preprocessing rules from disk."""
    global model, metadata
    if os.path.exists(MODEL_PATH) and os.path.exists(METADATA_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            with open(METADATA_PATH, "r") as f:
                metadata = json.load(f)
            print("Successfully loaded Random Forest Model and Metadata.")
            return True
        except Exception as e:
            print(f"Error loading model artifacts: {e}")
            return False
    else:
        print("Model files not found. Please run train_model.py first.")
        return False

# Load model on startup
model_loaded = load_ml_model()

@app.route('/')
def index():
    """Landing Page route."""
    return render_template('index.html')

@app.route('/about')
def about():
    """About Page route detailing the project, model, and workflow."""
    return render_template('about.html', metadata=metadata)

@app.route('/apply', methods=['GET', 'POST'])
def apply():
    """Loan Application Form route."""
    if not model_loaded:
        # Try to reload the model in case it was trained after startup
        if not load_ml_model():
            return "Error: Machine Learning model is not loaded. Please run 'train_model.py' first.", 500

    if request.method == 'POST':
        # 1. RETRIEVE FORM INPUTS
        try:
            applicant_name = request.form.get('applicant_name', 'Anonymous Applicant').strip()
            
            # Numeric inputs
            applicant_income = float(request.form.get('applicant_income', 0))
            coapplicant_income = float(request.form.get('coapplicant_income', 0))
            loan_amount = float(request.form.get('loan_amount', 0))
            loan_term = float(request.form.get('loan_term', 360))
            
            # Categorical inputs (collect original labels to store in DB & display to user)
            gender = request.form.get('gender')
            married = request.form.get('married')
            dependents = request.form.get('dependents')
            education = request.form.get('education')
            self_employed = request.form.get('self_employed')
            credit_history = float(request.form.get('credit_history', 1.0)) # 1.0 or 0.0
            property_area = request.form.get('property_area')
            
            # Store the raw inputs for DB logging and display
            raw_input_data = {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": loan_term,
                "Credit_History": "Yes" if credit_history == 1.0 else "No",
                "Property_Area": property_area
            }
            
            # 2. PREPROCESS & ENCODE FOR PREDICTION
            # Load mapping configurations from metadata
            mappings = metadata['feature_mappings']
            
            # Convert categorical form inputs to mapped numbers (matching the training set)
            gender_encoded = mappings['Gender'].get(gender, metadata['imputation_values']['Gender'])
            married_encoded = mappings['Married'].get(married, metadata['imputation_values']['Married'])
            dependents_encoded = mappings['Dependents'].get(dependents, metadata['imputation_values']['Dependents'])
            education_encoded = mappings['Education'].get(education, 0) # Fallback to Not Graduate
            self_employed_encoded = mappings['Self_Employed'].get(self_employed, metadata['imputation_values']['Self_Employed'])
            property_area_encoded = mappings['Property_Area'].get(property_area, 0)
            
            # Construct feature array in the exact order model was trained on
            # Order: ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
            #         'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 
            #         'Credit_History', 'Property_Area']
            features_list = [[
                gender_encoded,
                married_encoded,
                dependents_encoded,
                education_encoded,
                self_employed_encoded,
                applicant_income,
                coapplicant_income,
                loan_amount,
                loan_term,
                credit_history,
                property_area_encoded
            ]]
            
            import pandas as pd
            features_df = pd.DataFrame(features_list, columns=metadata['features'])
            
            # 3. RUN MODEL PREDICTION
            prediction_encoded = model.predict(features_df)[0]  # Returns 1 or 0
            probabilities = model.predict_proba(features_df)[0] # Returns [prob_reject, prob_approve]
            
            prob_approve = probabilities[1]
            prob_reject = probabilities[0]
            
            # Map predictions back to user-friendly text
            if prediction_encoded == 1:
                prediction_text = "Approved"
                probability = prob_approve
                confidence = prob_approve
            else:
                prediction_text = "Rejected"
                probability = prob_approve # probability of being approved
                confidence = prob_reject   # confidence in this decision
                
            # 4. SAVE PREDICTION TO DATABASE (MongoDB with SQLite fallback)
            db_helper.save_prediction(
                applicant_name=applicant_name,
                input_data=raw_input_data,
                prediction=prediction_text,
                probability=probability
            )
            
            # Render results template
            return render_template(
                'result.html',
                applicant_name=applicant_name,
                prediction=prediction_text,
                probability=round(probability * 100, 2),
                confidence=round(confidence * 100, 2),
                raw_inputs=raw_input_data
            )
            
        except Exception as e:
            print(f"Error during loan prediction: {e}")
            return f"An error occurred during prediction: {e}", 400

    # GET request shows the application form
    return render_template('apply.html')

@app.route('/dashboard')
def dashboard():
    """Dashboard Page route with history and metrics."""
    if not model_loaded:
        load_ml_model()
        
    predictions = db_helper.get_predictions(limit=50)
    stats = db_helper.get_statistics()
    
    return render_template(
        'dashboard.html',
        predictions=predictions,
        stats=stats,
        model_metrics=metadata.get("metrics") if metadata else None
    )

@app.route('/api/stats')
def api_stats():
    """REST API endpoint returning statistical analytics data for Chart.js."""
    stats = db_helper.get_statistics()
    return jsonify(stats)

if __name__ == '__main__':
    # Make sure model is loaded before running
    load_ml_model()
    app.run(debug=True, port=5000)
