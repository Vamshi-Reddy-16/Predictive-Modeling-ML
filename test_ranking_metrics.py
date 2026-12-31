import unittest
from ranking_metrics import roc_auc

class RankingMetricsTests(unittest.TestCase):
    def test_perfect_reversed_and_tied(self):
        self.assertEqual(roc_auc([0,1],[.1,.9]),1)
        self.assertEqual(roc_auc([0,1],[.9,.1]),0)
        self.assertEqual(roc_auc([0,1],[.5,.5]),.5)
    def test_multiple_ties(self):
        self.assertEqual(roc_auc([0,1,0,1],[1,1,2,2]),.5)
    def test_single_class_and_nonfinite(self):
        for y,s in (([1,1],[0,1]),([0,1],[0,float("nan")])):
            with self.assertRaises(ValueError):
                roc_auc(y,s)
