import numpy as np
import pytest
from evaluate import evaluate_model

class GoodModel:
    def predict_proba(self,X):
        return np.array([[0.1,0.9],[0.85,0.15],[0.2,0.8],[0.9,0.1]])

class BadModel:
    def predict_proba(self,X):
        return np.array([[0.9,0.1],[0.1,0.9],[0.9,0.1],[0.1,0.9]])

def test_quality_gate_passes_good_model():
    X_test=np.zeros((4,4))
    y_test=np.array([1,0,1,0])
    report=evaluate_model(GoodModel(), X_test, y_test)
    assert report['passed_quality_gate'] is True

def test_quality_gate_blocks_bad_model():
    X_test=np.zeros((4,4))
    y_test=np.array([1,0,1,0])
    with pytest.raises(RuntimeError,match='failed quality gates'):
        evaluate_model(BadModel(),X_test,y_test)