# Customer-Churn-Prediction
This project focuses on Customer Churn Prediction using the Telco Customer Churn dataset. The main objective is to identify customers who are likely to leave the telecom company by analyzing their demographic information, service subscriptions, and billing data.

This project aims to predict customer churn for a telecom company using the Telco Customer Churn dataset.
The goal is to build an accurate and interpretable machine learning model that helps the company retain valuable customers by understanding key churn factors.

## Key Steps
Data Understanding & Preprocessing
Handled missing values and data inconsistencies.
Removed non-informative columns like customerID.
Converted numeric and categorical variables to suitable formats.
Feature Engineering
Detected and removed low-variance features (PhoneService).
Identified correlations between numerical features (MonthlyCharges, TotalCharges).
Prepared the dataset for model training.
Data Encoding
Applied One-Hot Encoding for categorical variables.
Ensured the target variable Churn remains binary (0/1).
Modeling & Evaluation
Trained multiple ML algorithms: Logistic Regression, Random Forest, and SVM.

## Evaluated models using:
Accuracy
Precision
Recall
F1-score
Confusion Matrix
Random Forest achieved the best overall performance.

## Results Interpretation
Identified key drivers of churn (e.g., high monthly charges, short tenure).
Visualized model performance metrics.
Used feature importance to understand variable influence.

## Visualization & Dashboard
Built visual dashboards to show churn distribution, correlations, and model results.
Enhanced interpretability using interactive plots.

## Conclusion & Future Work
Successfully predicted customer churn with strong performance.

## Future improvements:
Hyperparameter optimization
Advanced models (e.g., Gradient Boosting, Deep Learning)
Real-time deployment with APIs or dashboards.

## Tools and Technologies
Language: Python
Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
Notebook: Jupyter / Google Colab
Visualization: Matplotlib, Seaborn, Plotly
