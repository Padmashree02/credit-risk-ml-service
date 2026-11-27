import json
import time 
import numpy as np 
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

MIN_F1_SCORE = 0.75
MIN_ROC_AUC=0.80
MAX_AVG_LATENCY_MS = 20.0

# Defined the thresholds : quality gates
def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_version: str='v1.0.0') -> dict:
    
    #Measure inference latency
    start_time = time.perf_counter()
    y_probs= model.predict_proba(X_test)[:,1]
    elapsed_ms= (time.perf_counter() - start_time) * 1000
    avg_latency_ms = elapsed_ms / len(X_test)

    y_preds= (y_probs >= 0.5).astype(int)

    #Measure metrics
    metrics={
        'model_version': model_version,
        'num_samples': int(len(X_test)),
        'f1_score': round(float(f1_score(y_test, y_preds)),4),
        'roc_auc': round(float(roc_auc_score(y_test, y_probs)),4),
        'precision': round(float(precision_score(y_test, y_preds)),4),
        'recall': round(float(recall_score(y_test, y_preds)),4),
        'avg_latency_ms': round(float(avg_latency_ms),4)
    }

    #Check quality gates
    failures=[]
    if metrics['f1_score'] < MIN_F1_SCORE:
        failures.append(f'F1 {metrics['f1_score']} < threshold {MIN_F1_SCORE}')
    if metrics['roc_auc'] < MIN_ROC_AUC:
        failures.append(f'ROC-AUC {metrics['roc_auc']} < threshold {MIN_ROC_AUC}')
    if metrics['avg_latency_ms'] > MAX_AVG_LATENCY_MS:
        failures.append(f'Latency {metrics['avg_latency_ms']}ms > threshold {MAX_AVG_LATENCY_MS}ms')

    metrics['passed_quality_gate'] = len(failures) == 0
    metrics['gate_failures'] = failures

    #Saving the output into JSON format
    with open('eval_report.json','w') as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))

    #Block deployment if the quality gate check fails
    if failures:
        raise RuntimeError(f'Model failed quality gates: {failures}')

    return metrics