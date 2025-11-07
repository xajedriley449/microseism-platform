from sqlalchemy.orm import Session
from app.models.prediction import Prediction
from app.models.microseism import Microseism
from app.ml.predictor import Predictor
from datetime import datetime

class PredictionService:
    def __init__(self, db: Session):
        self.db = db
        self.predictor = Predictor()

    def predict_by_ids(self, ids: list[int]):
        results = []
        rows = self.db.query(Microseism).filter(Microseism.id.in_(ids)).all()
        for r in rows:
            out = self.predictor.predict_one({
                "energy": r.energy, "magnitude": r.magnitude, "x": r.x, "y": r.y, "z": r.z
            })
            pred = Prediction(
                created_at=datetime.utcnow(),
                input_ref=r.id,
                risk_score=out["risk_score"],
                magnitude_pred=out["magnitude_pred"]
            )
            self.db.add(pred)
            self.db.commit()
            self.db.refresh(pred)
            results.append(pred)
        return results
