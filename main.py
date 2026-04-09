from fastapi import FastAPI
import joblib
import pandas as pd
import numpy as np
from pydantic import BaseModel
import sys

def lower_sex(X):
    X = X.copy()
    if 'sex' in X.columns:
        X['sex'] = X['sex'].str.lower().fillna(np.nan).astype('object')
    return X

def upper_embarked(X):
    X = X.copy()
    if 'embarked' in X.columns:
        X['embarked'] = X['embarked'].str.upper().fillna(np.nan).astype('object')
    return X

import __main__
__main__.lower_sex=lower_sex
__main__.upper_embarked=upper_embarked
model=joblib.load("titanic_model_pipeline.pkl")
app = FastAPI()

class PassengerData(BaseModel):
    sibsp: int
    sex: str
    parch: int
    fare: float = 100
    age: float
    pclass: int
    embarked: str

@app.get("/")
def welcome_msg():
    return {"message": "Welcome to Titanic Survivor Prediction!"}

@app.get("/info")
def home():
    return {"message": "This is the home page of the Titanic Survivor Prediction API. Enter ur input values to get the prediction result.",
            "model_used": "Logistic Regression",
            "datasets": "Titanic dataset"}

@app.post("/predict")
def predict_survival(passenger_data: PassengerData):
    data_dict = passenger_data.model_dump()
    input_df=pd.DataFrame([data_dict])
    prediction=model.predict(input_df)[0]
    pred_Prob=model.predict_proba(input_df)[0][1]
    status="Survived" if prediction==1 else "RIP Mate"

    return {
        "result":status,
        "surival Probability": f"{round(pred_Prob*100, 2)}%"
    }
    