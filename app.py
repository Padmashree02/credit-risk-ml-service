from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, HTTPException
from schemas import ModelInput, ModelOutput, run_safe_inference
import os
import time
from monitoring import METRICS, check_data_drift, log_prediction_event
import joblib

MODEL_VERSION = os.getenv("MODEL_VERSION","v1.0.0")

logging.basicConfig(level=logging.INFO)
logger =logging.getLogger('ml-service')

#To hold the loaded models into dictionary form
ml_artifacts={}

#For testing purpose- to load dummy model
class FallbackDummyModel:
    def predict_proba(self, X):
        return [[0.2,0.8]]

@asynccontextmanager
async def lifespan(app: FastAPI):
    #Server starts
    logger.info('Loading Ml model artifacts into memory')
    ml_artifacts['model']=joblib.load('credit_model.joblib')
    yield
    #Server stopped
    ml_artifacts.clear()
    logger.info('cleaned the ML model artifacts')

app= FastAPI(
    title='Production ML inference service',
    version='1.0.0',
    lifespan=lifespan
)

@app.get('/health')
def health_check():
    model_ready='model' in ml_artifacts and ml_artifacts['model'] is not None
    if not model_ready:
        #If model_ready has no model loaded
        raise HTTPException(status_code=503, detail='Model not loaded')
    return {'status':'healthy','model_loaded': True, 'version': '1.0.0'}

@app.post('/predict', response_model=ModelOutput)
def predict(payload: ModelInput):
    start= time.perf_counter()
    try:
        model=ml_artifacts['model']
        result=run_safe_inference(model,payload.model_dump())
        latency_ms= (time.perf_counter() - start) * 1000

        log_prediction_event(
            request_id= payload.request_id,
            features=payload.model_dump(),
            prediction=result.probability,
            latency_ms=latency_ms,
            model_version=result.model_version
        )
        return result
    except Exception as exc:
        latency_ms=(time.perf_counter() - start) * 1000
        log_prediction_event(
            request_id= payload.request_id,
            features=payload.model_dump(),
            prediction =-1.0,
            latency_ms= latency_ms,
            model_version= MODEL_VERSION,
            status= 'error' 
        )
        raise HTTPException(status_code=500, detail="Internal inference failure")

@app.get('/metrics')
def get_metrics():
    total= METRICS['total_requests']
    avg_latency=(METRICS['total_latency_ms'] / total) if total > 0 else 0.0
    return {
        'total_requests': total,
        'failed_requests': METRICS['failed_requests'],
        'avg_latency_ms': round(avg_latency, 2),
        'drift_status': check_data_drift()
    }