import json, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from train import select_threshold,clean
ROOT=Path(__file__).resolve().parent
class TrainingTest(unittest.TestCase):
    def test_threshold_matches_f1(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.4,.4,.8])
        t=select_threshold(y,p)
        self.assertAlmostEqual(f1_score(y,p>=t),max(f1_score(y,p>=x) for x in p))
    def test_manifest_groups_disjoint(self):
        m=pd.read_csv(ROOT/'artifacts/split_manifest.csv')
        self.assertEqual(m.groupby('group').partition.nunique().max(),1)
        report=json.loads((ROOT/'artifacts/metrics.json').read_text())
        self.assertEqual(m.partition.value_counts().to_dict(),{k:v['rows'] for k,v in report['split'].items()})
    def test_clean_preserves_missing_employment(self):
        raw=pd.read_csv(ROOT/'credit_risk_dataset.csv')
        df=clean(raw)
        self.assertTrue(df.person_emp_length.isna().any())
        self.assertTrue(np.allclose(df.loan_percent_income,df.loan_amnt/df.person_income))
if __name__=='__main__':unittest.main(verbosity=2)
