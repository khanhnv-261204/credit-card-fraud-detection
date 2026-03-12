from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("D:\\Python\\credit-card-fraud-detection\\models\\fraud_model.pkl")

@app.post("/predict")

def predict(data: dict):

    df = pd.DataFrame([data])

    prediction = model.predict(df)

    return {"fraud_prediction": int(prediction[0])}