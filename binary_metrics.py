"""Dependency-free binary classification metrics."""
def binary_metrics(actual, predicted):
    actual, predicted = list(actual), list(predicted)
    if not actual or len(actual) != len(predicted) or any(v not in (0,1) for v in actual+predicted):
        raise ValueError("Require equally sized nonempty binary labels")
    tp = sum(a == p == 1 for a,p in zip(actual,predicted))
    tn = sum(a == p == 0 for a,p in zip(actual,predicted))
    fp = sum(a == 0 and p == 1 for a,p in zip(actual,predicted))
    fn = sum(a == 1 and p == 0 for a,p in zip(actual,predicted))
    def ratio(n,d):
        return n/d if d else 0.0
    return {"tp":tp,"tn":tn,"fp":fp,"fn":fn,"accuracy":ratio(tp+tn,len(actual)),
            "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn),
            "specificity":ratio(tn,tn+fp),
            "balanced_accuracy":(ratio(tp,tp+fn)+ratio(tn,tn+fp))/2 if tp+fn and tn+fp else None}
