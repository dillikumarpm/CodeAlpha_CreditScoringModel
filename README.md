# CodeAlpha Credit Scoring Model

## Project Overview

This project is Task 1 of the CodeAlpha Machine Learning Internship.

The goal is to predict credit risk using machine learning algorithms based on financial information.

## Dataset

- Name: German Credit Dataset
- Source: UCI Machine Learning Repository
- Records: 1000
- Features: 20 original features
- Good Credit: 700
- Bad Credit: 300

Dataset Link:
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Models Used

- Logistic Regression
- Random Forest

## Project Workflow

1. Load the dataset.
2. Prepare and preprocess the data.
3. Perform feature engineering.
4. Split data into training and testing sets.
5. Train both machine learning models.
6. Evaluate model performance.
7. Save the trained model.
8. Accept user inputs and predict credit risk.

## Model Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.76 | 0.5714 | 0.8000 | 0.6667 | 0.8151 |
| Random Forest | 0.77 | 0.6061 | 0.6667 | 0.6349 | 0.7813 |

Logistic Regression was saved because it achieved the higher test ROC-AUC.

## Project Structure

CodeAlpha_CreditScoringModel/
- credit_scoring.py
- requirements.txt
- README.md
- .gitignore
- data/
- models/
- outputs/

## Installation

Install the required libraries.

    python -m pip install pandas numpy scikit-learn matplotlib joblib

## Run Training

    python credit_scoring.py --train-only

## Run Prediction

    python credit_scoring.py --predict-only

## Sample Prediction

The program accepts loan details and produces a credit risk category.

Example output

    Probability of BAD credit : 32.1%
    Predicted credit risk     : LOW RISK

Results depend on the input values.

## Generated Files

- models/credit_model.joblib
- outputs/metrics.csv
- outputs/confusion_matrices.png
- outputs/roc_curves.png

## Conclusion

Both models were trained and evaluated using the German Credit Dataset.

Logistic Regression achieved 76% accuracy and Random Forest achieved 77% accuracy. Logistic Regression was selected based on its higher ROC-AUC.

## Disclaimer

This project is for educational purposes only. It should not be used for real lending decisions.

## Internship

CodeAlpha Machine Learning Internship

Task 1: Credit Scoring Model