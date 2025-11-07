from fastapi import APIRouter
from .endpoints import data, predict, visualize, auth

api_router = APIRouter()
api_router.include_router(data.router, prefix="/data", tags=["data"])
api_router.include_router(predict.router, prefix="/predict", tags=["predict"])
api_router.include_router(visualize.router, prefix="/visualize", tags=["visualize"])
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
