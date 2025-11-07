from fastapi import APIRouter, Depends, UploadFile, File
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.microseism import MicroseismCreate, MicroseismOut
from app.services.data_service import DataService

router = APIRouter()

@router.post("/upload")
async def upload_data(file: UploadFile = File(...), db: Session = Depends(get_db)):
    # 简化：仅返回文件名
    return {"filename": file.filename}

@router.post("/", response_model=MicroseismOut)
def create_item(item: MicroseismCreate, db: Session = Depends(get_db)):
    return DataService(db).create(item)

@router.get("/", response_model=list[MicroseismOut])
def list_items(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    return DataService(db).list(skip=skip, limit=limit)
