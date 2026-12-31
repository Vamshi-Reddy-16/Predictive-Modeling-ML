"""Binary probability calibration summaries."""
import math

def calibration_summary(actual, probabilities, bins=10):
    actual, probabilities = list(actual), list(probabilities)
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    if not actual or len(actual)!=len(probabilities) or any(a not in (0,1) for a in actual):
        raise ValueError("Invalid binary labels")
    if any(not math.isfinite(p) or not 0<=p<=1 for p in probabilities):
        raise ValueError("Probabilities must be finite and in [0,1]")
    groups = [[] for _ in range(bins)]
    for a,p in zip(actual,probabilities):
        groups[min(int(p*bins),bins-1)].append((a,p))
    rows = [{"lower":i/bins,"upper":(i+1)/bins,"count":len(g),
             "observed":sum(a for a,p in g)/len(g),
             "predicted":sum(p for a,p in g)/len(g)}
            for i,g in enumerate(groups) if g]
    ece = sum(r["count"] * abs(r["observed"] - r["predicted"]) for r in rows) / len(actual)
    return {"brier":sum((a-p)**2 for a,p in zip(actual,probabilities))/len(actual),
            "ece": ece, "bins":rows}
