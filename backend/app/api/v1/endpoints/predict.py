from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.prediction import PredictionCreate, PredictionOut
from app.services.prediction_service import PredictionService

router = APIRouter()

@router.post("/", response_model=list[PredictionOut])
def predict(payload: PredictionCreate, db: Session = Depends(get_db)):
    return PredictionService(db).predict_by_ids(payload.input_ids)
