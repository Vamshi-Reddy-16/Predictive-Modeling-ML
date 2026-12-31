import unittest
from binary_metrics import binary_metrics
from stratified_indices import stratified_holdout
from threshold_analysis import threshold_table
from calibration import calibration_summary

class DiagnosticsTests(unittest.TestCase):
    def test_metrics(self):
        m=binary_metrics([1,1,0,0],[1,0,1,0])
        self.assertEqual(m["f1"],0.5)
        self.assertEqual(m["fp"],1)
        self.assertEqual(m["specificity"], 0.5)
        self.assertEqual(m["balanced_accuracy"], 0.5)
        self.assertIsNone(binary_metrics([0], [0])["balanced_accuracy"])
        with self.assertRaises(ValueError):
            binary_metrics([],[])
    def test_split(self):
        labels=[0]*5+[1]*5
        train,test=stratified_holdout(labels,0.4)
        self.assertEqual(len(test),4)
        self.assertEqual(set(train)&set(test),set())
        self.assertEqual({labels[i] for i in test},{0,1})
        self.assertEqual((train,test),stratified_holdout(labels,0.4))
    def test_threshold(self):
        rows=threshold_table([0,1],[0.4,0.6],[0.5,0.8])
        self.assertEqual(rows[0]["accuracy"],1)
        self.assertEqual(rows[1]["recall"],0)
    def test_calibration(self):
        result = calibration_summary([0,1],[0.2,0.8])
        self.assertAlmostEqual(result["brier"],0.04)
        self.assertAlmostEqual(result["ece"],0.2)
        self.assertEqual(calibration_summary([0,1],[0,1])["ece"],0)
        self.assertEqual(calibration_summary([1],[1])["bins"][0]["observed"],1)

if __name__ == "__main__":
    unittest.main()
