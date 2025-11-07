from pydantic import BaseModel
from datetime import datetime

class PredictionCreate(BaseModel):
    input_ids: list[int]

class PredictionOut(BaseModel):
    id: int
    created_at: datetime
    input_ref: int
    risk_score: float
    magnitude_pred: float
    class Config:
        from_attributes = True
