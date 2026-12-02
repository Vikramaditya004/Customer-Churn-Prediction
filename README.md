
# Customer Churn Prediction

## 1. Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave the company or continue using its services.

The project uses historical customer data to identify churn patterns and generate predictions using a trained Random Forest classification model.

A Streamlit web application allows users to enter customer details and receive churn predictions.

## 2. Project Objectives

- Analyze customer data and identify churn patterns.
- Perform data preprocessing and exploratory data analysis.
- Apply feature engineering techniques.
- Train and evaluate multiple Machine Learning models.
- Tune model hyperparameters.
- Build an interactive prediction application.
- Deploy the application for public access.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Jupyter Notebook
- VS Code
- Git and GitHub

## 4. Dataset

Dataset: IBM Telco Customer Churn

- Total records: 7,043
- Original columns: 21
- Target variable: Churn
- Classes: Yes and No

The target variable indicates whether a customer has left the company.

## 5. Machine Learning Workflow

1. Data Collection
2. Data Validation
3. Data Preprocessing
4. Exploratory Data Analysis (EDA)
5. Feature Engineering
6. Model Training
7. Model Evaluation
8. Hyperparameter Tuning
9. Threshold Selection
10. Model Saving
11. Streamlit Application Development

## 6. Models Implemented

- Logistic Regression
- Decision Tree
- Random Forest

RandomizedSearchCV was used for hyperparameter tuning of Decision Tree and Random Forest models.

The tuned Random Forest model was selected as the final model.

## 7. Final Model Performance

Selected model: Tuned Random Forest

Classification threshold: 0.55

| Metric | Result |
|---|---:|
| Accuracy | 76.08% |
| Precision | 53.52% |
| Recall | 75.13% |
| F1 Score | 62.51% |

These results are from the project's test-set evaluation and are development estimates.

## 8. Feature Engineering

The following features were created:

- TenureGroup: Categorizes customers based on their tenure.
- TotalServices: Counts the number of subscribed services.

The application calculates these features automatically before generating predictions.

## 9. Project Structure

Customer_Churn_ML/
- app/
  - app.py
- data/
  - raw/
  - processed/
- notebooks/
- models/
  - customer_churn_model.joblib
- logs/
- reports/
- tests/
- requirements.txt
- README.md
- .gitignore

## 10. Installation and Setup

Clone the repository:

    git clone YOUR_GITHUB_REPOSITORY_URL

Navigate to the project folder:

    cd Customer_Churn_ML

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows:

    .venv\Scripts\activate

Install dependencies:

    pip install -r requirements.txt

## 11. Run the Application

Execute:

    python -m streamlit run app/app.py

The Streamlit application will open in your browser.

Enter customer details to receive a churn probability and prediction.

## 12. Model Artifact

The trained model is saved using Joblib.

File:

    models/customer_churn_model.joblib

The artifact contains:
- Trained Machine Learning pipeline
- Classification threshold
- Model name
- Target class mapping

## 13. Future Improvements

- Prediction history and analytics dashboard
- Improved input validation
- Model monitoring
- Cloud deployment
- Automated model retraining

## 14. Disclaimer

Predictions are estimates based on patterns learned from historical data. They should support, not replace, business decisions.
