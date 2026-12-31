"""Threshold-independent ROC AUC for binary labels, including tied scores."""
import math
from itertools import groupby

def roc_auc(actual, scores):
    actual, scores = list(actual), list(scores)
    if (not actual or len(actual) != len(scores) or
            any(y not in (0, 1) for y in actual) or
            any(not math.isfinite(s) for s in scores)):
        raise ValueError("Require matching binary labels and finite scores")
    positives = sum(actual)
    negatives = len(actual) - positives
    if not positives or not negatives:
        raise ValueError("ROC AUC requires both classes")
    # Count negative/positive pairs: half credit for tied scores.
    seen_negatives = 0
    credit = 0.0
    for _, group in groupby(sorted(zip(scores, actual)), key=lambda row: row[0]):
        labels = [y for _, y in group]
        pos = sum(labels)
        neg = len(labels) - pos
        credit += pos * (seen_negatives + neg / 2)
        seen_negatives += neg
    return credit / (positives * negatives)
