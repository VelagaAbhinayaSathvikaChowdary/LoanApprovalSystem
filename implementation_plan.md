# Implementation Plan - SmartLoan AI - Intelligent Loan Approval Prediction System

This document outlines the proposed design, folder structure, machine learning pipeline, database scheme, and web application architecture for **SmartLoan AI**, an internship-level, beginner-friendly machine learning project.

---

## User Review Required

> [!IMPORTANT]
> - **MongoDB Integration**: MongoDB is currently running on the local system as a Windows service. The Flask application will connect to it locally at `mongodb://localhost:27017/`. If there are any connection issues, the app will gracefully log the error and use a lightweight local SQLite database as a backup database, ensuring that the application remains fully functional.
> - **Categorical Encoding**: To keep the project beginner-friendly, categorical features will be preprocessed using manual label mapping. This is extremely intuitive for a beginner to explain during a viva, as they can explain exactly how categorical strings (like "Male", "Yes", etc.) map to numeric inputs for the Machine Learning model.
> - **Charts using Chart.js**: We will use Chart.js to build dynamic, interactive charts on the Dashboard page showing prediction distribution (Approved vs. Rejected) and average applicant income by approval status.

---

## Open Questions

- None at the moment. The requirements are clear, and the Kaggle dataset is already present in the workspace.

---

## Proposed Project Structure

We will organize the project using a professional and clean folder structure:

```text
LoanPredictionSystem/
│
├── dataset/                     # Project dataset
│   ├── train_u6lujuX_CVtuZ9i.csv
│   └── test_Y3wMUE5_7gLdaTN.csv
│
├── ml_model/                    # Saved ML model and preprocessing artifacts
│   ├── loan_model.pkl           # Trained Random Forest classifier
│   └── model_metadata.json      # Preprocessing parameters & training metrics
│
├── static/                      # Static assets for the web app
│   ├── css/
│   │   └── style.css            # Custom premium styling (modern banking theme)
│   ├── js/
│   │   ├── main.js              # Form validation and dynamic UI elements
│   │   └── dashboard.js         # Chart.js rendering logic
│   └── images/                  # Graphical assets / logos
│
├── templates/                   # Jinja2 HTML templates
│   ├── layout.html              # Base layout with navigation and footer
│   ├── index.html               # Landing page with animated hero section
│   ├── about.html               # Detailed explanation of project and ML concepts
│   ├── apply.html               # Interactive loan application form
│   ├── result.html              # Loan approval prediction results
│   └── dashboard.html           # Live analytics and database history dashboard
│
├── utilities/                   # Core business logic helpers
│   ├── __init__.py
│   └── db_helper.py             # MongoDB connection, retrieval, and SQLite backup logic
│
├── app.py                       # Python Flask server containing routes
├── train_model.py               # ML training script to generate the model & metadata
├── smartloan_pipeline_tutorial.py # Self-contained step-by-step tutorial script (highly annotated)
├── requirements.txt             # Python dependencies
└── README.md                    # Detailed documentation and installation guide
```

---

## Proposed Changes

### 1. Root Configuration & Scripts

#### [NEW] [requirements.txt](file:///c:/Users/vasch/Documents/LoanPredictionSystem/requirements.txt)
- Define required libraries:
  - `Flask==3.0.3`
  - `pymongo==4.7.2`
  - `pandas==2.2.2`
  - `numpy==1.26.4`
  - `scikit-learn==1.5.0`
  - `jinja2==3.1.4`

#### [NEW] [train_model.py](file:///c:/Users/vasch/Documents/LoanPredictionSystem/train_model.py)
- Load the dataset `dataset/train_u6lujuX_CVtuZ9i.csv` (after moving files into `dataset/`).
- Clean the dataset:
  - Impute categorical columns (`Gender`, `Married`, `Dependents`, `Self_Employed`, `Credit_History`) with their mode.
  - Impute numerical columns (`LoanAmount`, `Loan_Amount_Term`) with their median and mode respectively.
- Encode categorical features using manual label mapping.
- Split data into train-test sets (80% train, 20% test).
- Train a `RandomForestClassifier` with hyperparameter documentation (e.g. `n_estimators=100`, `random_state=42`, `max_depth=10`).
- Evaluate model performance: calculate Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
- Save the model to `ml_model/loan_model.pkl` using `pickle`.
- Save preprocessing details and metrics to `ml_model/model_metadata.json` for easy retrieval.

#### [NEW] [smartloan_pipeline_tutorial.py](file:///c:/Users/vasch/Documents/LoanPredictionSystem/smartloan_pipeline_tutorial.py)
- A single, fully self-contained script written specifically for the user's viva explanation.
- Walks through:
  1. Loading the dataset.
  2. Imputing and preprocessing.
  3. Feature selection and mapping.
  4. Training the Random Forest.
  5. Generating evaluation metrics and confusion matrix.
  6. Demo of predicting a dummy application.
  7. Database insertion example (MongoDB / backup).
- Employs extensive step-by-step annotations.

### 2. Utilities

#### [NEW] [db_helper.py](file:///c:/Users/vasch/Documents/LoanPredictionSystem/utilities/db_helper.py)
- Code that manages connection to MongoDB (`smartloan_db`).
- Implements:
  - `save_prediction(applicant_name, application_data, prediction, probability)`: Stores the prediction history.
  - `get_predictions()`: Fetches the history to display on the dashboard.
- Features automatic SQLite fallback: if MongoDB is unavailable or fails, it writes to a local database `smartloan_backup.db` and log a warning. This ensures the app is robust.

### 3. Backend Flask App

#### [NEW] [app.py](file:///c:/Users/vasch/Documents/LoanPredictionSystem/app.py)
- Initialize Flask app.
- Load the trained Random Forest model and preprocessor metadata on startup.
- Implement the following routes:
  - `/` (Home): Renders the landing page.
  - `/about`: Renders the about/explanation page.
  - `/apply`: Displays the loan application form (GET) and processes inputs (POST).
  - `/result`: Displays prediction outcomes.
  - `/dashboard`: Shows total prediction count, accuracy stats, historical applications, and database history.
  - `/api/stats`: Returns JSON summary data of predictions (Approved vs. Rejected, Average Income) to feed Chart.js.

### 4. Frontend Templates (Jinja2)

#### [NEW] [layout.html](file:///c:/Users/vasch/Documents/LoanPredictionSystem/templates/layout.html)
- Standard HTML skeleton using Bootstrap 5 CDN, FontAwesome for modern banking-style icons, and a custom navigation bar and footer.

#### [NEW] [index.html](file:///c:/Users/vasch/Documents/LoanPredictionSystem/templates/index.html)
- Hero section with banking styling: "SmartLoan AI - Make Data-Driven Lending Decisions Instantly."
- Feature cards, statistics, clear call-to-actions ("Apply for Loan", "About the System").

#### [NEW] [about.html](file:///c:/Users/vasch/Documents/LoanPredictionSystem/templates/about.html)
- Beginner-friendly explanations:
  - What is this project?
  - What is Machine Learning?
  - Random Forest Classifier (explained simply as an ensemble of Decision Trees that vote on the final loan decision).
  - Preprocessing and feature descriptions.
  - Visual flowchart of the ML pipeline.

#### [NEW] [apply.html](file:///c:/Users/vasch/Documents/LoanPredictionSystem/templates/apply.html)
- A styled bank-style application form collecting:
  - `Applicant_Name`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`.
- Integrates client-side validation and responsive columns.

#### [NEW] [result.html](file:///c:/Users/vasch/Documents/LoanPredictionSystem/templates/result.html)
- Dynamic design based on model outcome:
  - Approved: Premium green theme, confirmation text, probability gauge.
  - Rejected: Warm orange/red theme, helpful tip (e.g. "Focus on building your credit history"), probability gauge.
- Breakdown of features submitted.

#### [NEW] [dashboard.html](file:///c:/Users/vasch/Documents/LoanPredictionSystem/templates/dashboard.html)
- Overall status cards: Total predictions, approval rate, model training accuracy.
- Split screen: Chart.js visualization canvas on the left, historical data table on the right.

### 5. Static Assets

#### [NEW] [style.css](file:///c:/Users/vasch/Documents/LoanPredictionSystem/static/css/style.css)
- Custom CSS with a polished blue and white banking color palette, hover effects, CSS animations, and soft shadows.

#### [NEW] [main.js](file:///c:/Users/vasch/Documents/LoanPredictionSystem/static/js/main.js)
- Minor interaction logic and styling.

#### [NEW] [dashboard.js](file:///c:/Users/vasch/Documents/LoanPredictionSystem/static/js/dashboard.js)
- Fetch statistical data from `/api/stats` and render charts:
  - Bar Chart / Pie Chart: "Loan Status Distribution" (Approved vs Rejected).
  - Radar or Doughnut Chart: Credit History influence.

---

## Verification Plan

### Automated Tests
- Run `python train_model.py` to verify model is created, saved, and prints appropriate training metrics.
- Run `python smartloan_pipeline_tutorial.py` to confirm execution of the tutorial pipeline.
- Verify MongoDB collection insertion from command line or python checks.

### Manual Verification
1. Run `python app.py` to start the Flask dev server.
2. Open the web app on `http://127.0.0.1:5000/`.
3. Navigate through all pages (Home, About, Form, Result, Dashboard).
4. Fill out the application form with various test cases (e.g., strong applicant: Graduate, Credit History = 1.0, high income vs. weak applicant: Credit History = 0.0, low income) and verify the model output and DB saving.
5. Inspect the Dashboard to verify that prediction history, charts, and metrics update correctly.
6. Verify SQLite fallback behavior by briefly disconnecting or stopping MongoDB if possible (optional).
