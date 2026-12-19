"""
CodeAlpha Machine Learning Internship - Task 1: Credit Scoring Model
Dataset : Statlog (German Credit Data), UCI Machine Learning Repository
NOTE    : Educational project only. Not for real lending decisions.

Usage:
    python credit_scoring.py                 -> train, evaluate, save, then predict
    python credit_scoring.py --predict-only  -> load saved model and predict
    python credit_scoring.py --train-only    -> only train and evaluate
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files, do not open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "german.data"
MODEL_PATH = BASE_DIR / "models" / "credit_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)
RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Dataset columns (german.data has no header row)
# ----------------------------------------------------------------------------
COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings", "employment", "installment_rate", "personal_status",
    "other_debtors", "residence_since", "property", "age",
    "other_installment_plans", "housing", "existing_credits", "job",
    "dependents", "telephone", "foreign_worker", "target",
]

# Numeric inputs: key, label, unit/help, min, max, integer?
NUMERIC_INPUTS = [
    ("duration", "Loan duration", "months", 4, 72, True),
    ("credit_amount", "Credit amount", "Deutsche Mark (DM) - old currency used in dataset", 250, 20000, False),
    ("installment_rate", "Installment rate", "code 1 to 4; higher = EMI takes bigger share of income", 1, 4, True),
    ("residence_since", "Time at present residence", "code 1 to 4; higher = longer stay", 1, 4, True),
    ("age", "Age", "years", 18, 80, True),
    ("existing_credits", "Existing credits at this bank", "count (1 to 4)", 1, 4, True),
    ("dependents", "People you financially support", "dataset code: 1 or 2", 1, 2, True),
]

# Categorical inputs: key -> (label, {dataset_code: human readable text})
CATEGORY_OPTIONS = {
    "checking_status": ("Checking account status", {
        "A11": "Balance below 0 DM (overdrawn)",
        "A12": "Balance 0 to 200 DM",
        "A13": "Balance 200 DM or more",
        "A14": "No checking account",
    }),
    "credit_history": ("Credit history", {
        "A30": "No credits taken / all paid back duly",
        "A31": "All credits at this bank paid back duly",
        "A32": "Existing credits paid back duly till now",
        "A33": "Delay in paying back in the past",
        "A34": "Critical account / other credits elsewhere",
    }),
    "purpose": ("Loan purpose", {
        "A40": "New car",
        "A41": "Used car",
        "A42": "Furniture / equipment",
        "A43": "Radio / television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Others",
    }),
    "savings": ("Savings account / bonds", {
        "A61": "Below 100 DM",
        "A62": "100 to 500 DM",
        "A63": "500 to 1000 DM",
        "A64": "1000 DM or more",
        "A65": "Unknown / no savings account",
    }),
    "employment": ("Present employment duration", {
        "A71": "Unemployed",
        "A72": "Less than 1 year",
        "A73": "1 to 4 years",
        "A74": "4 to 7 years",
        "A75": "7 years or more",
    }),
    "housing": ("Housing", {
        "A151": "Rent",
        "A152": "Own",
        "A153": "Free (family / employer)",
    }),
    "job": ("Job type", {
        "A171": "Unemployed / unskilled non-resident",
        "A172": "Unskilled resident",
        "A173": "Skilled employee / official",
        "A174": "Management / self-employed / highly qualified",
    }),
    "property": ("Biggest property you own", {
        "A121": "Real estate",
        "A122": "Building society savings / life insurance",
        "A123": "Car or other property",
        "A124": "Unknown / no property",
    }),
}

NUMERIC_BASE = [item[0] for item in NUMERIC_INPUTS]
ENGINEERED = ["monthly_payment", "log_credit_amount", "is_young", "payment_burden"]
NUMERIC_FEATURES = NUMERIC_BASE + ENGINEERED
CATEGORICAL_FEATURES = list(CATEGORY_OPTIONS.keys())


# ----------------------------------------------------------------------------
# Data loading and preparation
# ----------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Dataset illa. UCI-la irundhu download panren...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        except Exception as error:
            print(f"Download fail aachu: {error}")
            print("Manual-ah download pannunga:")
            print("https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data")
            print(f"Then german.data file-ah inga podunga: {DATA_PATH}")
            sys.exit(1)

    df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=COLUMNS)
    if df.shape != (1000, 21):
        print(f"Warning: expected shape (1000, 21) but got {df.shape}. File-ah check pannunga.")

    # Treat common placeholders as missing values
    df = df.replace(["?", "NA", "nan", ""], np.nan)
    for col in NUMERIC_BASE:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering (used for both training and prediction)."""
    df = df.copy()
    df["monthly_payment"] = df["credit_amount"] / df["duration"].clip(lower=1)
    df["log_credit_amount"] = np.log1p(df["credit_amount"])
    df["is_young"] = (df["age"] < 25).astype(int)
    df["payment_burden"] = df["monthly_payment"] * df["installment_rate"]
    return df


def build_pipeline(model) -> Pipeline:
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_steps, NUMERIC_FEATURES),
        ("cat", categorical_steps, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocessor), ("model", model)])


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------
def train_and_evaluate() -> None:
    df = load_data()
    print(f"\nDataset shape: {df.shape}")
    print(f"Missing values total: {int(df.isna().sum().sum())}")

    # In the dataset: 1 = good credit, 2 = bad credit. We predict BAD credit (1).
    y = (df["target"] == 2).astype(int)
    X = add_features(df)[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    print(f"Good credit: {int((y == 0).sum())}, Bad credit: {int((y == 1).sum())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, rows = {}, []
    for name, model in models.items():
        pipe = build_pipeline(model)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        res = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
            "CV ROC-AUC (5-fold, train)": cv_auc,
        }
        rows.append(res)
        results[name] = {"pipe": pipe, "pred": pred, "prob": prob, "auc": res["ROC-AUC"]}

    metrics = pd.DataFrame(rows).set_index("Model").round(4)
    print("\n=== Test set results (Bad credit = positive class) ===")
    print(metrics.to_string())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT_DIR / "metrics.csv")

    # Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, res) in zip(axes, results.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, res["pred"], display_labels=["Good", "Bad"],
            ax=ax, cmap="Blues", colorbar=False,
        )
        ax.set_title(f"{name}\nConfusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, res in results.items():
        RocCurveDisplay.from_predictions(
            y_test, res["prob"], name=f"{name} (AUC = {res['auc']:.3f})", ax=ax
        )
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC Curves - Credit Scoring")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    # Save the best model (highest test ROC-AUC)
    best_name = max(results, key=lambda k: results[k]["auc"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": results[best_name]["pipe"], "model_name": best_name}, MODEL_PATH)
    print(f"\nBest model (by ROC-AUC): {best_name}")
    print(f"Model saved   : {MODEL_PATH}")
    print(f"Plots + CSV   : {OUTPUT_DIR}")


# ----------------------------------------------------------------------------
# Terminal prediction
# ----------------------------------------------------------------------------
def ask_number(label, help_text, low, high, integer):
    while True:
        raw = input(f"{label} ({help_text}) [{low}-{high}]: ").strip().replace(",", "")
        try:
            value = int(raw) if integer else float(raw)
        except ValueError:
            print("  Number mattum type pannunga.")
            continue
        if low <= value <= high:
            return value
        print(f"  Value {low} to {high} kulla irukkanum.")


def ask_choice(label, options):
    print(f"\n{label}:")
    codes = list(options.keys())
    for i, code in enumerate(codes, start=1):
        print(f"  {i}. {options[code]}")
    while True:
        raw = input(f"Choose 1-{len(codes)}: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(codes):
            return codes[int(raw) - 1]
        print("  Sariyana option number kudunga.")


def risk_band(prob_bad):
    if prob_bad < 0.35:
        return "LOW RISK"
    if prob_bad < 0.60:
        return "MEDIUM RISK"
    return "HIGH RISK"


def predict_from_terminal() -> None:
    if not MODEL_PATH.exists():
        print("Saved model illa. First `python credit_scoring.py` run pannunga.")
        return
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["pipeline"]

    print("\n" + "=" * 60)
    print(" CREDIT RISK PREDICTION (Educational demo only)")
    print(f" Model: {bundle['model_name']}")
    print(" Amounts are in Deutsche Mark (DM) because the dataset is from 1994.")
    print("=" * 60)

    while True:
        record = {}
        for key, label, help_text, low, high, integer in NUMERIC_INPUTS:
            record[key] = ask_number(label, help_text, low, high, integer)
        for key, (label, options) in CATEGORY_OPTIONS.items():
            record[key] = ask_choice(label, options)

        row = add_features(pd.DataFrame([record]))[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        prob_bad = float(pipe.predict_proba(row)[0, 1])

        print("\n" + "-" * 60)
        print(f" Probability of BAD credit : {prob_bad * 100:.1f}%")
        print(f" Predicted credit risk     : {risk_band(prob_bad)}")
        print(" (Educational model - real loan decision-ku use pannadheenga.)")
        print("-" * 60)

        again = input("\nAnother prediction? (y/n): ").strip().lower()
        if again != "y":
            print("Thank you!")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeAlpha Credit Scoring Model")
    parser.add_argument("--predict-only", action="store_true", help="skip training")
    parser.add_argument("--train-only", action="store_true", help="skip terminal prediction")
    args = parser.parse_args()

    if not args.predict_only:
        train_and_evaluate()
    if not args.train_only:
        choice = "y" if args.predict_only else input("\nPrediction try pannalaama? (y/n): ").strip().lower()
        if choice == "y":
            predict_from_terminal()


if __name__ == "__main__":
    main()