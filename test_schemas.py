import pytest
from pydantic import ValidationError
from schemas import ModelInput, run_safe_inference

class DummyModel:
    #Dummymodel
    def predict_proba(self, X):
        return[[0.15, 0.85]]

def test_valid_pyload_and_column_order():
    # Example : input features are purposely in the wrong order
    payload = {
        'loan_amount': 15000.0,
        'credit_score': 720,
        'income': 85000.0,
        'age': 30,
        'request_id': 'req-001'
    }
    inp = ModelInput(**payload)
    arr = inp.to_feature_array()
    # Actual feacture column order
    assert list(arr[0]) == [30.0, 85000.0, 720.0, 15000.0]

def test_reject_negative_age():
    with pytest.raises(ValidationError):
        ModelInput(request_id = 'req-002', age=-5, income=5000, credit_score= 700, loan_amount= 5000)

def test_reject_nan_income():
    with pytest.raises(ValidationError):
        ModelInput(request_id = 'req-003', age=28, income=float('nan'), credit_score= 700, loan_amount= 5000)

def test_reject_out_of_bound_credit_score():
    with pytest.raises(ValidationError):
        ModelInput(request_id = 'req-004', age=28, income=60000, credit_score= 999, loan_amount= 5000)

def test_end_to_end_safe_inference():
    payload = {'request_id': 'req-005', 'age':35, 'income':90000, 'credit_score': 680, 'loan_amount': 20000}
    result = run_safe_inference(DummyModel(),payload)
    assert result.risk_tier == 'HIGH'
    assert result.probability == 0.85