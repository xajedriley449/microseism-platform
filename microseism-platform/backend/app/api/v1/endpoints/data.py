from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import datetime
import pandas as pd
import numpy as np
import io
import logging

from app.core.database import get_db
from app.models.microseism import Microseism
from app.schemas.microseism import (
    MicroseismResponse,
    MicroseismCreate,
    MicroseismUpdate,
    UploadResponse,
    MicroseismStats,
    PaginatedMicroseismResponse
)

router = APIRouter()
logger = logging.getLogger(__name__)


# ==================== 数据查询 ====================

@router.get("", response_model=PaginatedMicroseismResponse)
async def get_data(
    page: int = Query(1, ge=1, description="页码（从1开始）"),
    page_size: int = Query(100, ge=1, le=1000, description="每页数量"),
    db: Session = Depends(get_db)
):
    """分页查询微震数据
    
    Args:
        page: 页码（从 1 开始）
        page_size: 每页数量（默认 100，最大 1000）
        db: 数据库会话
    
    Returns:
        分页数据和统计信息
    """
    # 计算 skip
    skip = (page - 1) * page_size
    
    # 查询总数
    query = db.query(Microseism)
    total = query.count()
    
    # 查询当前页数据
    data = query.order_by(Microseism.timestamp.desc())\
        .offset(skip)\
        .limit(page_size)\
        .all()
    
    # 计算总页数
    total_pages = (total + page_size - 1) // page_size
    
    logger.info(f"📄 分页查询: page={page}, page_size={page_size}, total={total}, returned={len(data)}")
    
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "data": data
    }


@router.get("/{data_id}", response_model=MicroseismResponse)
async def get_data_by_id(
    data_id: int,
    db: Session = Depends(get_db)
):
    """根据 ID 查询单条数据"""
    data = db.query(Microseism).filter(Microseism.id == data_id).first()
    
    if not data:
        raise HTTPException(status_code=404, detail="数据不存在")
    
    return data


# ==================== 文件上传 ====================

@router.post("/upload", response_model=UploadResponse)
async def upload_data(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    上传微震数据文件
    
    支持格式：
    1. 标准格式: timestamp,energy,magnitude,x,y,z
    2. 分离时间格式: date,time,x,y,z,e
    3. 空格分隔格式: x y z e t
    """
    
    logger.info(f"📁 接收到文件: {file.filename}")
    
    # 检查文件格式
    allowed_extensions = ['.csv', '.txt', '.xlsx']
    if not any(file.filename.endswith(ext) for ext in allowed_extensions):
        raise HTTPException(
            status_code=400,
            detail=f"仅支持 {', '.join(allowed_extensions)} 格式"
        )
    
    try:
        # 读取文件内容
        content = await file.read()
        logger.info(f"✅ 文件读取成功，大小: {len(content)} 字节")
        
        # 解析文件
        df = parse_file(content, file.filename)
        logger.info(f"✅ 文件解析成功，行数: {len(df)}, 列: {list(df.columns)}")
        
        # 数据格式检测与转换
        df = detect_and_transform_format(df)
        logger.info(f"✅ 格式转换成功，最终行数: {len(df)}")
        
        # 数据验证
        validate_dataframe(df)
        
        # 批量插入数据库
        records = df.to_dict('records')
        db_objects = []
        
        for record in records:
            obj = Microseism(**record)
            if obj.magnitude is None or pd.isna(obj.magnitude):
                obj.calculate_magnitude()
            db_objects.append(obj)
        
        db.bulk_save_objects(db_objects)
        db.commit()
        
        logger.info(f"✅ 成功插入 {len(records)} 条数据到数据库")
        
        return UploadResponse(
            message=f"成功上传 {len(records)} 条数据",
            count=len(records),
            format_detected=detect_format_name(df)
        )
    
    except Exception as e:
        db.rollback()
        logger.error(f"❌ 数据上传失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 数据创建 ====================

@router.post("", response_model=MicroseismResponse)
async def create_data(
    data: MicroseismCreate,
    db: Session = Depends(get_db)
):
    """创建单条微震数据"""
    db_data = Microseism(**data.model_dump())
    
    # 如果没有 magnitude，自动计算
    if db_data.magnitude is None:
        db_data.calculate_magnitude()
    
    db.add(db_data)
    db.commit()
    db.refresh(db_data)
    
    logger.info(f"创建数据: ID={db_data.id}")
    
    return db_data


# ==================== 数据更新 ====================

@router.put("/{data_id}", response_model=MicroseismResponse)
async def update_data(
    data_id: int,
    data: MicroseismUpdate,
    db: Session = Depends(get_db)
):
    """更新微震数据"""
    db_data = db.query(Microseism).filter(Microseism.id == data_id).first()
    
    if not db_data:
        raise HTTPException(status_code=404, detail="数据不存在")
    
    # 更新字段
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(db_data, key, value)
    
    # 如果更新了 energy，重新计算 magnitude
    if 'energy' in update_data:
        db_data.calculate_magnitude()
    
    db.commit()
    db.refresh(db_data)
    
    logger.info(f"更新数据: ID={data_id}")
    
    return db_data


# ==================== 数据删除 ====================

@router.delete("/{data_id}")
async def delete_data(
    data_id: int,
    db: Session = Depends(get_db)
):
    """删除微震数据"""
    db_data = db.query(Microseism).filter(Microseism.id == data_id).first()
    
    if not db_data:
        raise HTTPException(status_code=404, detail="数据不存在")
    
    db.delete(db_data)
    db.commit()
    
    logger.info(f"删除数据: ID={data_id}")
    
    return {"message": "删除成功"}


@router.delete("")
async def delete_batch(
    ids: List[int],
    db: Session = Depends(get_db)
):
    """批量删除微震数据"""
    count = db.query(Microseism).filter(Microseism.id.in_(ids)).delete(synchronize_session=False)
    db.commit()
    
    logger.info(f"批量删除 {count} 条数据")
    
    return {"message": f"成功删除 {count} 条数据"}


# ==================== 数据统计 ====================

@router.get("/stats/summary", response_model=MicroseismStats)
async def get_stats(
    db: Session = Depends(get_db)
):
    """获取数据统计信息"""
    total = db.query(Microseism).count()
    
    if total == 0:
        return MicroseismStats(
            total=0,
            avg_energy=0,
            avg_magnitude=0,
            max_energy=0,
            min_energy=0
        )
    
    from sqlalchemy import func
    
    stats = db.query(
        func.count(Microseism.id).label('total'),
        func.avg(Microseism.energy).label('avg_energy'),
        func.avg(Microseism.magnitude).label('avg_magnitude'),
        func.max(Microseism.energy).label('max_energy'),
        func.min(Microseism.energy).label('min_energy')
    ).first()
    
    return MicroseismStats(
        total=stats.total,
        avg_energy=round(stats.avg_energy, 2),
        avg_magnitude=round(stats.avg_magnitude, 2),
        max_energy=round(stats.max_energy, 2),
        min_energy=round(stats.min_energy, 2)
    )


# ==================== 辅助函数 ====================

def parse_file(content: bytes, filename: str) -> pd.DataFrame:
    """解析文件内容"""
    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(content))
        elif filename.endswith('.txt'):
            df = pd.read_csv(io.BytesIO(content), sep=r'\s+')
        elif filename.endswith('.xlsx'):
            df = pd.read_excel(io.BytesIO(content))
        else:
            raise ValueError(f"不支持的文件格式: {filename}")
        
        logger.info(f"📊 解析结果: {len(df)} 行, 列: {list(df.columns)}")
        return df
    
    except Exception as e:
        # 尝试备用方案
        try:
            df = pd.read_csv(io.BytesIO(content), sep=r'\s+')
            logger.info(f"✅ 使用备用方案（空格分隔）解析成功")
            return df
        except:
            raise ValueError(f"文件解析失败: {e}")


def detect_and_transform_format(df: pd.DataFrame) -> pd.DataFrame:
    """检测数据格式并转换为标准格式"""
    
    # 格式1: date,time,x,y,z,e（分离时间格式）
    if all(col in df.columns for col in ['date', 'time', 'x', 'y', 'z', 'e']):
        logger.info("检测到分离时间格式 (date, time, x, y, z, e)")
        
        # 合并 date 和 time 为 timestamp
        df['timestamp'] = pd.to_datetime(
            df['date'].astype(str) + ' ' + df['time'].astype(str),
            format='%Y-%m-%d %H:%M:%S'
        )
        
        # 重命名 e 为 energy
        df = df.rename(columns={'e': 'energy'})
        
        # 计算 magnitude
        df['magnitude'] = np.log10(df['energy'] + 1) / 1.5
        df['magnitude'] = df['magnitude'].round(2)
        
        # 添加 source 字段
        df['source'] = 'file_import'
        
        # 删除原始列
        df = df.drop(columns=['date', 'time'])
    
    # 格式2: 标准格式
    elif all(col in df.columns for col in ['timestamp', 'energy', 'x', 'y', 'z']):
        logger.info("检测到标准格式 (timestamp, energy, x, y, z)")
        
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        if 'magnitude' not in df.columns or df['magnitude'].isna().any():
            df['magnitude'] = np.log10(df['energy'] + 1) / 1.5
            df['magnitude'] = df['magnitude'].round(2)
        
        if 'source' not in df.columns:
            df['source'] = 'file_import'
    
    else:
        raise ValueError(
            "无法识别数据格式。支持的格式：\n"
            "1. 标准格式: timestamp, energy, magnitude, x, y, z\n"
            "2. 分离时间: date, time, x, y, z, e"
        )
    
    return df


def validate_dataframe(df: pd.DataFrame):
    """验证数据框"""
    required_columns = ['timestamp', 'energy', 'x', 'y', 'z']
    missing_columns = set(required_columns) - set(df.columns)
    
    if missing_columns:
        raise ValueError(f"缺少必需字段: {missing_columns}")
    
    # 验证数据类型
    df['energy'] = df['energy'].astype(float)
    df['x'] = df['x'].astype(float)
    df['y'] = df['y'].astype(float)
    df['z'] = df['z'].astype(float)
    
    if 'magnitude' in df.columns:
        df['magnitude'] = df['magnitude'].astype(float)
    
    # 验证数据范围
    if (df['energy'] < 0).any():
        raise ValueError("能量值不能为负数")


def detect_format_name(df: pd.DataFrame) -> str:
    """检测数据格式名称"""
    if 'source' in df.columns:
        return "分离时间格式 (date, time, x, y, z, e)"
    return "标准格式"