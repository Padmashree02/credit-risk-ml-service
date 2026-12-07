from fastapi.testclient import TestClient
from app import app

def test_health_endpoint():
    with TestClient(app) as client:
        res= client.get('/health')
        assert res.status_code == 200
        assert res.json()['model_loaded'] is True

def test_predit_valid_request():
    with TestClient(app) as client:
        payload={
            'request_id':'api-001',
            'age':32,
            'income': 95000.0,
            'credit_score': 710,
            'loan_amount': 15000.0
        }

        res=client.post('/predict',json=payload)
        assert res.status_code==200
        body=res.json()
        assert body['risk_tier'] in ['LOW','MEDIUM','HIGH']
        assert 0.0 <= body['probability'] <= 1.0

def test_predict_rejects_invalid_input():
    with TestClient(app) as client:
        bad_payload={
            'request_id':'api-002',
            'age':-10,
            'income':95000.0,
            'credit_score':710,
            'loan_amount':15000.0
        }

        res = client.post('/predict',json=bad_payload)
        assert res.status_code==422