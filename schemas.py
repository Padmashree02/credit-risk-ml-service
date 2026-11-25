import math
from typing import Literal
import numpy as np
from pydantic import BaseModel, Field, field_validator

#Defined columns (input features)
FEATURE_COLOUMNS= ['age, income', 'credit_score', 'loan_amount']

class ModelInput(BaseModel):
    request_id: str = Field(..., min_length= 3, max_length= 64)
    age: int = Field(..., ge= 18, le= 120)
    income: float = Field(..., ge=0.0)
    credit_score: int = Field(..., ge=300, le=850)
    loan_amount: float = Field(..., gt=0.0)

    #Blocks NaN and Infinity type of values
    @field_validator('income', 'loan_amount')
    @classmethod
    def check_finite_numbers(cls, value: float) -> float:
        if math.isnan(value) or math.isinf(value):
            raise ValueError('Feature value cannot be either NaN or Infinity')
        return value

    #Exact column order
    def to_feature_array(self) -> np.ndarray:
        payload = self.model_dump()
        ordered = [payload[col] for col in FEATURE_COLOUMNS]
        return np.array([ordered], dtype= np.flot32)

class ModelOutput(BaseModel):
    request_id: str
    probability: float = Field(..., ge= 0.0, le=1.0)
    risk_tier: Literal['LOW', 'MEDIUM', 'HIGH']
    model_version: str

def run_safe_inference(model, raw_payload: dict) -> ModelOutput:
    #Validate and order input features
    validated_input= ModelInput(**raw_payload)
    X = validated_input.to_feature_array()

    #Predict probability
    prob = float(model.predict_proba(X)[0][1])

    #Output form : convert raw probability into expected (buisness) format
    tier = 'HIGH' if prob >= 0.7 else tier = 'MEDIUM' if prob >=0.3 else 'LOW'
    return ModelInput(
        request_id = validated_input.request_id,
        probability = round(prob,4),
        risk_tier=tier,
        model_version='v1.0.0'
    )