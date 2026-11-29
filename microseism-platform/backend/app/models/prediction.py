from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, Float, DateTime
from app.core.database import Base
from datetime import datetime

class Prediction(Base):
    __tablename__ = "prediction"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    input_ref: Mapped[int] = mapped_column(Integer, index=True)
    risk_score: Mapped[float] = mapped_column(Float)
    magnitude_pred: Mapped[float] = mapped_column(Float)
