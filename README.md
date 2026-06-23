# SmartLoan AI – Intelligent Loan Approval Prediction System

SmartLoan AI is an internship-grade, beginner-friendly machine learning web application that predicts whether a loan application is likely to be approved. It features a modern, responsive bank-themed frontend, a Flask server, MongoDB storage with local SQLite fallback, and a Random Forest Classifier.

This repository is optimized for quick learning and includes detailed explanations, making it perfect for academic project evaluations and viva examinations.

---

## 📂 Project Folder Structure

```text
LoanPredictionSystem/
│
├── dataset/                     # Contains Kaggle dataset files
│   ├── train_u6lujuX_CVtuZ9i.csv # Used to train the model
│   └── test_Y3wMUE5_7gLdaTN.csv  # Unseen testing dataset
│
├── ml_model/                    # Saved ML artifacts
│   ├── loan_model.pkl           # Serialized Random Forest model (generated during training)
│   └── model_metadata.json      # Preprocessing metadata & model evaluation scores
│
├── static/                      # Static resources
│   ├── css/
│   │   └── style.css            # Custom stylesheet implementing deep blue banking theme
│   └── js/
│       ├── main.js              # General client-side interactions
│       └── dashboard.js         # Chart.js visualization logic
│
├── templates/                   # Jinja2 HTML views
│   ├── layout.html              # Base layout with responsive navigation and footer
│   ├── index.html               # Landing page with animated hero section & feature lists
│   ├── about.html               # Deep-dive explanations of ML algorithms & data attributes
│   ├── apply.html               # Loan details input form with interactive validation
│   ├── result.html              # Predictions result showing decision gauges
│   └── dashboard.html           # Live analytics dashboard displaying db stats and history
│
├── utilities/                   # Core business logic helpers
│   ├── __init__.py
│   └── db_helper.py             # Dual MongoDB and SQLite backup data logger
│
├── app.py                       # Python Flask server containing route handlers
├── train_model.py               # ML training pipeline script
├── smartloan_pipeline_tutorial.py # Self-contained step-by-step viva reference tutorial
├── requirements.txt             # Python packages needed
└── README.md                    # System documentation
```

---

## ⚙️ Prerequisites & Installation

### 1. Install Python
Ensure that Python 3.8+ (tested up to 3.13) is installed. You can check your version in your shell using:
```bash
python --version
```

### 2. Set Up MongoDB
SmartLoan AI is configured to log applicant records in a MongoDB server:
1. Ensure a MongoDB instance is running locally on port `27017` (Default MongoDB port).
2. *Note: If MongoDB is not installed or running, the application will automatically fall back to logging records in a local SQLite database file (`smartloan_backup.db`). The application will not crash and remains 100% functional!*

### 3. Install Python Dependencies
Install all required libraries using pip:
```bash
pip install -r requirements.txt
```

---

## 🚀 Execution Steps

Follow these steps in order to run the system:

### Step 1: Train the Machine Learning Model
First, run the training pipeline script. This processes the Kaggle training dataset, encodes features, fits the Random Forest model, and exports the serialized `.pkl` files:
```bash
python train_model.py
```
*Expected Output:*
- Prints model metrics (Accuracy, Precision, Recall, Confusion Matrix).
- Creates the `ml_model/loan_model.pkl` and `ml_model/model_metadata.json` files.

### Step 2: Run the Web Server
Launch the Flask development server:
```bash
python app.py
```
*Expected Output:*
- Logs database connection status (MongoDB connection success or SQLite fallback warning).
- Starts a local web server at `http://127.0.0.1:5000/`.

### Step 3: Open the App
Open your web browser and navigate to:
[http://127.0.0.1:5000/](http://127.0.0.1:5000/)

---

## 💡 Machine Learning & Viva Cheat Sheet

Use these explanations to confidently answer examiner questions during your viva:

### 1. What dataset is used?
The project uses the popular **Kaggle Loan Prediction Dataset**. The target column is `Loan_Status` (Y / N), and the input features are Applicant Income, Co-applicant Income, Loan Amount, Loan Term, Credit History, Property Area, and demographic fields.

### 2. How are missing values imputed?
Missing values in categorical fields (Gender, Married, Dependents, Self_Employed, Credit_History) are imputed with their **Mode** (most frequent value). Missing values in numerical fields (LoanAmount) are imputed with their **Median** (middle value, which is less sensitive to outliers than the mean).

### 3. How does the Random Forest Classifier work?
Random Forest is an **Ensemble Learning** algorithm. Instead of using a single Decision Tree, it trains a collection of 100 decision trees (estimators). When a prediction is made, each tree votes on whether the loan should be "Approved" (1) or "Rejected" (0). The majority vote becomes the model's final prediction. This prevents overfitting and yields highly stable accuracy.

### 4. What are the key Evaluation Metrics?
- **Accuracy (84.55%)**: The percentage of correctly predicted loans out of total test loan applications.
- **Precision (84.38%)**: Out of all applications predicted as "Approved", how many were actually approved in reality.
- **Recall (95.29%)**: Out of all actual eligible loans, how many did our model successfully identify.
- **F1-Score (89.50%)**: The harmonic mean of Precision and Recall. It is a more robust metric when classes are unbalanced.
- **Confusion Matrix**: A $2 \times 2$ table showing True Negatives, False Positives, False Negatives, and True Positives.

### 5. Which feature is most important?
**Credit History** is by far the most dominant feature in this model. The decision trees split on Credit History first, because having a clear historical credit record is the strongest predictor of a customer's likelihood to repay.
