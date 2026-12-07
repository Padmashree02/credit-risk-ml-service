import json
import logging
import time
from collections import deque

logger = logging.getLogger('ml-telemetry')
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler= logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)

TRAINING_BASELINE={
    'age': 38.0,
    'income': 75000.0,
    'credit_score': 680.0,
    'loan_amount': 18000.0
}

RECENT_REQUEST= deque(maxlen=50)
METRICS= {'total_requests':0, 'failed_requests':0, 'total_latency_ms':0.0}

def log_prediction_event(
    request_id: str,
    features: dict,
    prediction: float,
    latency_ms: float,
    model_version: str,
    status: str='success'
) -> None:
    METRICS['total_requests'] +=1
    METRICS['total_latency_ms'] += latency_ms
    if status != 'success':
        METRICS['failed_requests'] +=1
    else:
        RECENT_REQUEST.append(features)

    event= {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'event': 'model_inference',
        'request_id': request_id,
        'status': status,
        'prediction': prediction,
        'latency_ms': round(latency_ms, 2),
        'model_version' : model_version
    }
    logger.info(json.dumps(event))

def check_data_drift(threshold_pct: float=0.25) -> dict:
    if len(RECENT_REQUEST) < 5:
        return {'drift_detected':False, 'reason': "Insufficeint live samples (<5)", 'alersts':[]}

    alerts=[]
    for feature, train_mean in TRAINING_BASELINE.items():
        live_values= [req[feature] for req in RECENT_REQUEST if feature in req]
        if not live_values:
            continue
        live_mean= sum(live_values) / len(live_values)
        pct_shift= abs(live_mean - train_mean) / max(abs(train_mean), 1e-6)
        if pct_shift > threshold_pct:
            alerts.append(
                f'{feature}: live_mean={live_mean:.1f} vs train_mean={train_mean:.1f} ({pct_shift:.0%} shifts)'
            )

    return {'drift_detector': len(alerts) >0, 'sample_size': len(RECENT_REQUEST), 'alerts': alerts}
