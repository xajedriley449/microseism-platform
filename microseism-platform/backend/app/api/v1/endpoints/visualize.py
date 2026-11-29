from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime
import math

from app.core.database import get_db
from app.models.microseism import Microseism
from app.schemas.microseism import MicroseismResponse
from pydantic import BaseModel

router = APIRouter()


class CoordinateRange(BaseModel):
    """坐标范围"""
    min: float
    max: float
    mean: float
    std: float


class TimeSeriesResponse(BaseModel):
    """时间序列响应"""
    data: list[MicroseismResponse]
    time_range: dict
    energy_range: dict
    x_range: CoordinateRange
    y_range: CoordinateRange
    z_range: CoordinateRange
    statistics: dict


def calculate_stats(values: list[float]) -> CoordinateRange:
    """计算统计信息"""
    if not values:
        return CoordinateRange(min=0, max=0, mean=0, std=0)
    
    n = len(values)
    min_val = min(values)
    max_val = max(values)
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / n
    std_val = math.sqrt(variance)
    
    return CoordinateRange(
        min=min_val,
        max=max_val,
        mean=mean_val,
        std=std_val
    )


@router.get("/timeseries", response_model=TimeSeriesResponse)
async def get_timeseries_data(
    start_time: Optional[str] = Query(None, description="开始时间 (ISO格式)"),
    end_time: Optional[str] = Query(None, description="结束时间 (ISO格式)"),
    limit: int = Query(10000, ge=1, le=50000, description="最大返回数量"),
    db: Session = Depends(get_db)
):
    """获取时间序列数据用于可视化，包含详细统计信息"""
    query = db.query(Microseism)
    
    # 时间过滤
    if start_time:
        start_dt = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
        query = query.filter(Microseism.timestamp >= start_dt)
    
    if end_time:
        end_dt = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
        query = query.filter(Microseism.timestamp <= end_dt)
    
    # 按时间排序并限制数量
    data = query.order_by(Microseism.timestamp.asc()).limit(limit).all()
    
    if not data:
        empty_range = CoordinateRange(min=0, max=0, mean=0, std=0)
        return TimeSeriesResponse(
            data=[],
            time_range={"min": "", "max": ""},
            energy_range={"min": 0, "max": 0},
            x_range=empty_range,
            y_range=empty_range,
            z_range=empty_range,
            statistics={}
        )
    
    # 提取各维度数据
    timestamps = [item.timestamp for item in data]
    energies = [item.energy for item in data]
    x_coords = [item.x for item in data]
    y_coords = [item.y for item in data]
    z_coords = [item.z for item in data]
    
    # 计算统计信息
    x_stats = calculate_stats(x_coords)
    y_stats = calculate_stats(y_coords)
    z_stats = calculate_stats(z_coords)
    energy_stats = calculate_stats(energies)
    
    # 计算能量分布
    energy_percentiles = sorted(energies)
    n = len(energy_percentiles)
    
    return TimeSeriesResponse(
        data=data,
        time_range={
            "min": min(timestamps).isoformat(),
            "max": max(timestamps).isoformat()
        },
        energy_range={
            "min": min(energies),
            "max": max(energies)
        },
        x_range=x_stats,
        y_range=y_stats,
        z_range=z_stats,
        statistics={
            "total_points": len(data),
            "energy_mean": energy_stats.mean,
            "energy_std": energy_stats.std,
            "energy_p50": energy_percentiles[n // 2],
            "energy_p90": energy_percentiles[int(n * 0.9)],
            "energy_p99": energy_percentiles[int(n * 0.99)],
            "coordinate_ranges": {
                "x": f"{x_stats.min:.2f} ~ {x_stats.max:.2f}",
                "y": f"{y_stats.min:.2f} ~ {y_stats.max:.2f}",
                "z": f"{z_stats.min:.2f} ~ {z_stats.max:.2f}"
            }
        }
    )