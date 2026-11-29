from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.api import api_router
from app.core.config import settings

# ✅ 修复：正确设置 docs_url 和 openapi_url
app = FastAPI(
    title="煤矿微震预测平台",
    description="微震数据管理与预测分析平台",
    version="1.0.0",
    docs_url="/docs",  # ✅ Swagger UI 路径
    redoc_url="/redoc",  # ✅ ReDoc 路径
    openapi_url="/openapi.json"  # ✅ OpenAPI schema 路径
)

# ✅ 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    #allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # 允许前端地址
    allow_origins=["*"],  # 开发环境允许所有来源
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有 HTTP 方法
    allow_headers=["*"],  # 允许所有请求头
    expose_headers=["*"]  # ✅ 重要：暴露所有响应头
)

# 最终路由变成：/api/v1 + /data + "" = /api/v1/data
app.include_router(api_router, prefix="/api/v1") 

@app.get("/health")
def health():
    return {"status": "ok", "version": "v1", "env": settings.ENV}

# ✅ 添加根路由
@app.get("/")
async def root():
    return {
        "message": "微震预测平台 API",
        "version": "1.0.0",
        "docs": f"{settings.API_V1_STR}/docs"
    }