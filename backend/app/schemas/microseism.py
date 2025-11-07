from pydantic import BaseModel
from datetime import datetime

class MicroseismBase(BaseModel):
    timestamp: datetime | None = None
    energy: float
    magnitude: float
    x: float
    y: float
    z: float
    source: str | None = None

class MicroseismCreate(MicroseismBase):
    pass

class MicroseismOut(MicroseismBase):
    id: int
    class Config:
        from_attributes = True
