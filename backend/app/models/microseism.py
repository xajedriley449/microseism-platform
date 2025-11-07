from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, Float, String, DateTime
from app.core.database import Base
from datetime import datetime

class Microseism(Base):
    __tablename__ = "microseism"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True, default=datetime.utcnow)
    energy: Mapped[float] = mapped_column(Float)
    magnitude: Mapped[float] = mapped_column(Float)
    x: Mapped[float] = mapped_column(Float)
    y: Mapped[float] = mapped_column(Float)
    z: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(64), default="sensor")
