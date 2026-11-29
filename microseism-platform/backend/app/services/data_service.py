from sqlalchemy.orm import Session
from app.models.microseism import Microseism
from app.schemas.microseism import MicroseismCreate

class DataService:
    def __init__(self, db: Session):
        self.db = db

    def create(self, item: MicroseismCreate) -> Microseism:
        obj = Microseism(**item.model_dump())
        self.db.add(obj)
        self.db.commit()
        self.db.refresh(obj)
        return obj

    def list(self, skip=0, limit=50):
        return self.db.query(Microseism).offset(skip).limit(limit).all()
