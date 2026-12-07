import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from evaluate import evaluate_model

rng= np.random.default_rng(seed=42)
n_samples= 1000

age= rng.integers(18,75,size=n_samples)
income= rng.normal(75000,25000,size=n_samples).clip(20000,250000)
credit_score= rng.integers(350,850, size=n_samples)
loan_amount= rng.normal(18000,8000, size=n_samples).clip(2000,80000)

X= np.column_stack([age, income, credit_score, loan_amount]).astype(np.float32)

risk_score=(700 - credit_score) * 0.01 + (loan_amount/income) * 3.0 + rng.normal(0, 0.3, n_samples)
y=(risk_score > 0.8).astype(int)

X_train, X_test, y_train, y_test= train_test_split(X,y,test_size=0.2, random_state=42)

model= RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train, y_train)

evaluate_model(model, X_test, y_test, model_version='v1.0.0')

joblib.dump(model, 'credit_model.joblib')
print('Saved verified model to credit_model.joblib')