import unittest
from fastapi.testclient import TestClient
from main import app
PAYLOAD={'person_age':30,'person_income':60000,'person_home_ownership':'RENT','person_emp_length':5,
         'loan_intent':'PERSONAL','loan_amnt':10000,'cb_person_default_on_file':'N','cb_person_cred_hist_length':6}
class APITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx=TestClient(app);cls.client=cls.ctx.__enter__()
    @classmethod
    def tearDownClass(cls):cls.ctx.__exit__(None,None,None)
    def test_prediction_and_exact_explanation(self):
        for payload in [PAYLOAD,{**PAYLOAD,'person_emp_length':None},{**PAYLOAD,'loan_amnt':30000,'person_income':35000}]:
            r=self.client.post('/predict',json=payload);self.assertEqual(r.status_code,200,r.text)
            d=r.json();self.assertTrue(0<=d['default_probability']<=1)
            self.assertEqual(d['default_prediction'],int(d['default_probability']>=d['threshold']))
            self.assertAlmostEqual(d['default_probability'],d['explanation']['reconstructed_probability'],places=5)
            self.assertEqual(len(d['explanation']['contributions']),9)
    def test_invalid_inputs(self):
        for change in [{'person_income':0},{'person_emp_length':31},{'loan_amnt':-1},{'loan_grade':'A'},{'loan_percent_income':0.2},{'person_home_ownership':'fake'}]:
            self.assertEqual(self.client.post('/predict',json={**PAYLOAD,**change}).status_code,422)
    def test_health_and_frontend(self):
        self.assertTrue(self.client.get('/health').json()['ready'])
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/script.js').status_code,200)
if __name__=='__main__':unittest.main(verbosity=2)
