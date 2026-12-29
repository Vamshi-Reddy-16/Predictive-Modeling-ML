"""Evaluate thresholds on validation predictions, not the final test set."""
import math
from binary_metrics import binary_metrics

def threshold_table(actual, probabilities, thresholds=(0.3,0.5,0.7)):
    actual, probabilities, thresholds = list(actual),list(probabilities),list(thresholds)
    if len(actual) != len(probabilities) or not thresholds or any(not math.isfinite(p) or not 0<=p<=1 for p in probabilities+thresholds):
        raise ValueError("Supply matching labels, probabilities and valid thresholds")
    return [{"threshold":t, **binary_metrics(actual,[int(p>=t) for p in probabilities])}
            for t in sorted(set(thresholds))]
