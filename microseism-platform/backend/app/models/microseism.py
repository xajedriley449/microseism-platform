from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, Float, String, DateTime
from app.core.database import Base
from datetime import datetime
import math


class Microseism(Base):
    """微震数据模型"""
    __tablename__ = "microseism"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True, default=datetime.utcnow)
    energy: Mapped[float] = mapped_column(Float)
    magnitude: Mapped[float] = mapped_column(Float, nullable=True)  # 允许为空
    x: Mapped[float] = mapped_column(Float)
    y: Mapped[float] = mapped_column(Float)
    z: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(64), default="sensor")
    
    def calculate_magnitude(self):
        """根据能量计算震级（经验公式）"""
        if self.energy > 0:
            # 震级 = log10(能量) / 1.5
            self.magnitude = round(math.log10(self.energy) / 1.5, 2)
        else:
            self.magnitude = 0.0
    
    def __repr__(self):
        return (
            f"<Microseism(id={self.id}, "
            f"timestamp={self.timestamp}, "
            f"energy={self.energy}, "
            f"magnitude={self.magnitude})>"
        )