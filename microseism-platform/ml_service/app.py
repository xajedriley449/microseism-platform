from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
import logging

app = FastAPI(title="ML Prediction Service", version="1.0.0")

# ✅ 全局模型变量
model = None
logger = logging.getLogger(__name__)

class PredictionInput(BaseModel):
    """预测输入数据"""
    features: list[list[float]]  # [[energy, magnitude, x, y, z], ...]

class PredictionOutput(BaseModel):
    """预测输出结果"""
    predictions: list[dict]  # [{"risk_score": 0.8, "magnitude_pred": 3.5}, ...]

@app.on_event("startup")
async def load_model():
    """启动时加载模型"""
    global model
    try:
        # ✅ 加载真实模型
        model = torch.load("/models/microseism_model.pth")
        model.eval()
        logger.info("✅ Model loaded successfully")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        raise

@app.post("/predict", response_model=PredictionOutput)
async def predict(data: PredictionInput):
    """执行批量预测"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # ✅ 转换为 Tensor
        input_tensor = torch.tensor(data.features, dtype=torch.float32)
        
        # ✅ 批量预测
        with torch.no_grad():
            outputs = model(input_tensor)
        
        # ✅ 解析结果
        results = []
        for output in outputs:
            results.append({
                "risk_score": float(output[0]),
                "magnitude_pred": float(output[1])
            })
        
        return PredictionOutput(predictions=results)
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "version": "1.0.0"
    }

@app.get("/model/info")
async def model_info():
    """模型信息"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": str(type(model).__name__),
        "input_shape": "(batch_size, 5)",  # energy, magnitude, x, y, z
        "output_shape": "(batch_size, 2)"  # risk_score, magnitude_pred
    }