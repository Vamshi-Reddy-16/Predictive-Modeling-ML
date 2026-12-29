"""Return disjoint train and test indices with both classes represented."""
import random

def stratified_holdout(labels, test_fraction=0.2, seed=42):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    if len(groups) < 2 or any(len(group) < 2 for group in groups.values()):
        raise ValueError("Each of at least two classes needs two samples")
    rng = random.Random(seed)
    train, test = [], []
    for group in groups.values():
        rng.shuffle(group)
        count = min(len(group)-1, max(1, round(len(group)*test_fraction)))
        test.extend(group[:count])
        train.extend(group[count:])
    return sorted(train), sorted(test)
