"""Compare stratified cross-validated Random Forest and majority baselines.

Run: python evaluate_baseline.py (requires pandas and scikit-learn).
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def main():
    data = pd.read_csv(Path(__file__).with_name("Titanic-Dataset.csv"))
    numeric = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    categorical = ["Sex", "Embarked"]
    X, y = data[numeric + categorical], data["Survived"]
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), categorical),
    ])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in [
        ("Majority baseline", DummyClassifier(strategy="most_frequent")),
        ("Random forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]:
        result = cross_validate(
            make_pipeline(preprocessing, model), X, y, cv=folds,
            scoring=["accuracy", "f1", "roc_auc"],
        )
        print(name)
        for metric in ("accuracy", "f1", "roc_auc"):
            scores = result["test_" + metric]
            print(f"  {metric}: {scores.mean():.3f} +/- {scores.std():.3f}")


if __name__ == "__main__":
    main()
