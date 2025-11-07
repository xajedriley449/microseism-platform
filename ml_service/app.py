from fastapi import FastAPI
from pydantic import BaseModel
from model_loader import load_model

app = FastAPI(title="ML Service")
model = load_model()

class PredictIn(BaseModel):
    batch: list[list[float]]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(payload: PredictIn):
    return {"y": model.predict(payload.batch)}
