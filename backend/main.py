from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import os
from fastapi.middleware.cors import CORSMiddleware

MODEL_PATH=os.path.join(os.path.dirname(__file__),'models','adaboost_model.pkl')
SCALER_PATH=os.path.join(os.path.dirname(__file__),'models','scaler.pkl')
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

app=FastAPI(title='Fraud Detection API')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

class TransactionData(BaseModel):
    features:list

@app.get('/')
def home():
    return{"message": "Fraud Detection API is running!"}

@app.post('/predict')
def predict(data:TransactionData):
    X=np.array(data.features).reshape(1,-1)
    X_scaled=scaler.transform(X)
    pred=model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0][1]
    return {"prediction": int(pred), "probability": float(prob)}
         
         