from fastapi import APIRouter
from .endpoints import data, visualize, auth, cad, prediction  # ✅ 新增 去掉 predict, 

api_router = APIRouter()

api_router.include_router(auth.router, prefix="/auth", tags=["认证"])
api_router.include_router(data.router, prefix="/data", tags=["数据管理"])
#api_router.include_router(predict.router, prefix="/predict", tags=["预测分析"])
api_router.include_router(visualize.router, prefix="/visualize", tags=["可视化"])
api_router.include_router(cad.router, prefix="/cad", tags=["CAD图纸"])  # ✅ 新增
api_router.include_router(prediction.router, prefix="/prediction", tags=["时空预测"])  # ✅ 新增

# ✅ 添加测试端点（必须在 include_router 之后）
@api_router.get("/test")
async def test_api():
    """测试 API v1 是否正常工作"""
    return {
        "message": "API v1 正常工作",
        "version": "1.0.0",
        "endpoints": {
            "auth": "/api/v1/auth",
            "data": "/api/v1/data",
            "visualize": "/api/v1/visualize",
            "cad": "/api/v1/cad",
            "prediction": "/api/v1/prediction"
        }
    }