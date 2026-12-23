"""Assess Random Forest probability calibration on Titanic data.

Requires pandas, numpy and scikit-learn. Run: python calibration_report.py
All probabilities are out-of-fold; preprocessing is fitted inside each fold.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def calibration_bins(y, probabilities, bins=10):
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if bins < 1 or len(y) == 0 or y.shape != probabilities.shape:
        raise ValueError("Invalid inputs")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite and in [0,1]")
    indices = np.minimum((probabilities * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = indices == i
        if mask.any():
            rows.append((i, int(mask.sum()), float(probabilities[mask].mean()), float(y[mask].mean())))
    error = sum(count * abs(predicted - observed) for _, count, predicted, observed in rows) / len(y)
    return rows, error


def main():
    data = pd.read_csv(Path(__file__).with_name("Titanic-Dataset.csv"))
    numeric = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    categorical = ["Sex", "Embarked"]
    X, y = data[numeric + categorical], data["Survived"]
    preprocessing = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), categorical),
    ])
    estimator = make_pipeline(preprocessing, RandomForestClassifier(n_estimators=100, random_state=42))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba")[:, 1]
    rows, ece = calibration_bins(y, probabilities)
    print(f"Brier score: {brier_score_loss(y, probabilities):.4f}")
    print(f"Log loss: {log_loss(y, probabilities):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y, probabilities):.4f}")
    print(f"Expected calibration error (10 equal-width bins): {ece:.4f}")
    print(f"{'Range':<12} {'Count':>6} {'Mean predicted':>15} {'Observed':>10}")
    for i, n, pred, obs in rows:
        print(f"{i/10:.1f}-{(i+1)/10:.1f} {n:12} {pred:15.3f} {obs:10.3f}")
    print("Exploratory calibration estimate on this dataset, not an external validation.")


if __name__ == "__main__":
    main()
