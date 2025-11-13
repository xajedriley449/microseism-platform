from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.api import api_router
from app.core.config import settings

app = FastAPI(title="煤矿微震预测平台")

# ✅ 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # 允许前端地址
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有 HTTP 方法
    allow_headers=["*"],  # 允许所有请求头
)

# 最终路由变成：/api/v1 + /data + "" = /api/v1/data
app.include_router(api_router, prefix="/api/v1") 

@app.get("/health")
def health():
    return {"status": "ok", "version": "v1", "env": settings.ENV}