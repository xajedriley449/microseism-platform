from fastapi import APIRouter
from app.core.security import create_access_token

router = APIRouter()

@router.post("/login")
def login(username: str, password: str):
    # 简化：不校验，返回token
    return {"access_token": create_access_token(username), "token_type": "bearer"}
