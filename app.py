from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, HTTPException
from schemas import ModelInput, ModelOutput, run_safe_inference
import os

MODEL_VERSION = os.getenv("MODEL_VERSION","v1.0.0")

logging.basicConfig(level=logging.INFO)
logger =logging.getLogger('ml-service')

#To hold the loaded models into dictionary form
ml_artifacts={}

class FallbackDummyModel:
    def predict_proba(self, X):
        return [[0.2,0.8]]

@asynccontextmanager
async def lifespan(app: FastAPI):
    #Server starts
    logger.info('Loading Ml model artifacts into memory')
    ml_artifacts['model']=FallbackDummyModel()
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
    try:
        model=ml_artifacts['model']
        result=run_safe_inference(model,payload.model_dump())
        return result
    except Exception as exc:
        logger.error(f'Inference error for request {payload.request_id}:{exc}')
        raise HTTPException(status_code=500, detail="Internal inference failure")