from fastapi.testclient import TestClient
from app import app
from monitoring import RECENT_REQUEST, check_data_drift

def test_metrics_and_drift_detection():
    RECENT_REQUEST.clear()
    with TestClient(app) as client:
        for i in range(5):
            payload={
                'request_id': f'drift-test-00{i}',
                'age':38,
                'income': 250000.0,
                'credit_score': 680,
                'loan_amount': 18000.0
            }
            res =client.post('/predict',json=payload)
            assert res.status_code == 200
            assert res.json()['request_id'] == f'drift-test-00{i}'

        metrics_res= client.get('/metrics')
        assert metrics_res.status_code == 200
        body= metrics_res.json()
        assert body['drift_status']['drift_detector'] is True
    