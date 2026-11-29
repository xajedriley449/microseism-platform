"""
微震数据的 Pydantic 模型（用于 API 请求/响应验证）
"""

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional, List


class MicroseismBase(BaseModel):
    """微震数据基础模型"""
    timestamp: datetime = Field(..., description="时间戳")
    energy: float = Field(..., ge=0, description="能量值")
    magnitude: Optional[float] = Field(None, ge=0, le=10, description="震级")
    x: float = Field(..., description="X 坐标")
    y: float = Field(..., description="Y 坐标")
    z: float = Field(..., description="Z 坐标（深度）")
    source: str = Field(default="sensor", description="数据来源")


class MicroseismCreate(MicroseismBase):
    """创建微震数据的请求模型"""
    pass


class MicroseismUpdate(BaseModel):
    """更新微震数据的请求模型（所有字段可选）"""
    timestamp: Optional[datetime] = None
    energy: Optional[float] = Field(None, ge=0)
    magnitude: Optional[float] = Field(None, ge=0, le=10)
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    source: Optional[str] = None


class MicroseismResponse(BaseModel):
    id: int
    timestamp: datetime
    energy: float
    magnitude: float
    x: float
    y: float
    z: float
    source: Optional[str] = None
    
    class Config:
        from_attributes = True


class MicroseismList(BaseModel):
    """微震数据列表响应"""
    total: int = Field(..., description="总数")
    items: list[MicroseismResponse] = Field(..., description="数据列表")


class MicroseismStats(BaseModel):
    """微震数据统计"""
    total: int = Field(..., description="总数")
    avg_energy: float = Field(..., description="平均能量")
    avg_magnitude: float = Field(..., description="平均震级")
    max_energy: float = Field(..., description="最大能量")
    min_energy: float = Field(..., description="最小能量")


class UploadResponse(BaseModel):
    """文件上传响应"""
    message: str = Field(..., description="提示信息")
    count: int = Field(..., description="上传数据条数")
    format_detected: str = Field(..., description="检测到的数据格式")
    
class PaginatedMicroseismResponse(BaseModel):
    """分页响应模型"""
    total: int                              # 总记录数
    page: int                               # 当前页码
    page_size: int                          # 每页大小
    total_pages: int                        # 总页数
    data: List[MicroseismResponse]          # 数据列表