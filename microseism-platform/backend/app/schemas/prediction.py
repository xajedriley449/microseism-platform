from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class ImageFrameInfo(BaseModel):
    """图像帧信息"""
    filename: str
    date: str
    frame_type: str  # 'original' 或 'predicted'
    index: int
    url: str

class PredictionFramesResponse(BaseModel):
    """预测图像帧响应"""
    original_frames: List[ImageFrameInfo]
    predicted_frames: List[ImageFrameInfo]
    combined_frames: List[ImageFrameInfo]
    boundary_index: int  # 真实与预测的分界索引

class TimeRangeRequest(BaseModel):
    """时间范围请求"""
    start_date: Optional[str] = None
    end_date: Optional[str] = None

class PredictionRequest(BaseModel):
    """预测请求"""
    model_type: str = "tx_cov"  # 模型类型
    # 预留：未来可以添加更多参数