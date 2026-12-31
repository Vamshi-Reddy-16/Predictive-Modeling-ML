# Titanic Survival Prediction

> Train and evaluate a Random Forest classifier for passenger survival prediction.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn)

## Overview

Train and evaluate a Random Forest classifier for passenger survival prediction. This learning-oriented project uses a Jupyter notebook to document the workflow and its outputs.

## Workflow

1. Clean missing values and encode categorical features.
2. Select features and split data into training and test sets.
3. Train a Random Forest classifier.
4. Evaluate accuracy, classification report and confusion matrix.
5. Visualize feature importance.

## Repository contents

| File | Purpose |
| --- | --- |
| [`PredictiveModel.ipynb`](./PredictiveModel.ipynb) | Notebook containing code and analysis |
| [`Titanic-Dataset.csv`](./Titanic-Dataset.csv) | Input dataset |

## Technology stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Jupyter, scikit-learn.

## Getting started

```bash
git clone https://github.com/Vamshi-Reddy-16/Predictive-Modeling-ML.git
cd Predictive-Modeling-ML
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn
python -m jupyter notebook PredictiveModel.ipynb
```

Run the notebook cells in order from the repository directory. Refer to the notebook for exact preprocessing choices and results.

## Author

[Kotha Vamshidhar Reddy](https://github.com/Vamshi-Reddy-16) · CSE (AI & ML)

## Model diagnostic utilities

Additional dependency-free functions support binary classification evaluation: `binary_metrics.py` (confusion counts and scores), `stratified_indices.py` (seeded holdout indices), `threshold_analysis.py` (validation threshold comparison), and `calibration.py` (Brier score and probability bins).

Run `python -m unittest test_model_diagnostics -v`. These utilities do not train a new model or report new Titanic results. Fit preprocessing only on training data and select thresholds on validation data, never on final test data.

`binary_metrics` also reports specificity and balanced accuracy (undefined when either class is absent). `calibration_summary` reports equal-width expected calibration error (ECE). `ranking_metrics.roc_auc` gives tie-aware ROC AUC without external dependencies and rejects single-class samples.
