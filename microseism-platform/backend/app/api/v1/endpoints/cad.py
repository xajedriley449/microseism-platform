from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Depends
from fastapi.responses import JSONResponse
from pathlib import Path
from datetime import datetime
import tempfile
import shutil
import logging
import asyncio
import time
from typing import Optional

from app.services.cad_service import CADService
from app.core.database import get_db
from sqlalchemy.orm import Session
from app.models.cad import CADFile, CADLayer, CADEntity
from sqlalchemy import text
import json

router = APIRouter()
logger = logging.getLogger(__name__)

# 配置
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
LARGE_FILE_SIZE = 50 * 1024 * 1024  # 50MB

@router.post("/upload", summary="上传CAD图纸")
async def upload_cad_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    上传并解析CAD图纸，保存到数据库供后续按需查询
    """
    
    file_extension = Path(file.filename).suffix.lower()
    
    if file_extension not in ['.dxf', '.dwg']:
        raise HTTPException(400, "仅支持 .dxf 和 .dwg 格式")
    
    contents = await file.read()
    file_size = len(contents)
    
    logger.info(f"收到文件: {file.filename}, 大小: {file_size / 1024 / 1024:.2f}MB")
    
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(400, f"文件过大，最大支持 {MAX_FILE_SIZE / 1024 / 1024}MB")
    
    tmp_path = None
    cad_service = None
    
    try:
        # 创建临时文件
        tmp_dir = Path("temp")
        tmp_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().timestamp()
        tmp_path = tmp_dir / f"{Path(file.filename).stem}_{timestamp}{file_extension}"
        
        with open(tmp_path, 'wb') as f:
            f.write(contents)
        
        logger.info(f"临时文件保存至: {tmp_path}")
        
        start_time = time.time()
        
        # 初始化CADService
        cad_service = CADService(str(tmp_path))
        
        # 获取元数据
        if file_size > LARGE_FILE_SIZE:
            bounds = await asyncio.to_thread(cad_service.get_bounds)
            layers = await asyncio.to_thread(cad_service.get_layers)
            statistics = await asyncio.to_thread(cad_service.get_statistics)
        else:
            bounds = cad_service.get_bounds()
            layers = cad_service.get_layers()
            statistics = cad_service.get_statistics()
        
        # 保存到数据库
        cad_file = CADFile(
            filename=file.filename,
            file_size=file_size,
            bounds=json.dumps(bounds),
            statistics=json.dumps(statistics),
            upload_time=datetime.now()
        )
        db.add(cad_file)
        db.flush()  # 获取cad_file.id
        
        # 保存图层信息
        from collections import Counter
        
        # 统计每个图层的实体数量 - 从 modelspace 中获取实体
        layer_counts = Counter()
        for entity in cad_service.modelspace:
            entity_data = cad_service._parse_entity(entity)
            if entity_data and entity_data.get('properties', {}).get('layer'):
                layer_counts[entity_data['properties']['layer']] += 1
        
        for layer_info in layers:
            cad_layer = CADLayer(
                cad_file_id=cad_file.id,
                layer_name=layer_info['name'],
                entity_count=layer_counts.get(layer_info['name'], 0),
                color=layer_info.get('color')
            )
            db.add(cad_layer)
        
        # 🔥 关键：分批保存实体数据到数据库
        await _save_entities_to_db(cad_service, cad_file.id, db)
        
        db.commit()
        
        parse_time = time.time() - start_time
        
        logger.info(f"文件处理完成: {file.filename}, 耗时: {parse_time:.2f}秒")
        
        return {
            "message": "上传成功",
            "file_id": cad_file.id,
            "filename": file.filename,
            "file_size": f"{file_size / 1024 / 1024:.2f}MB",
            "parse_time": f"{parse_time:.2f}s",
            "statistics": statistics,
            "layers": layers,
            "bounds": bounds,
            "is_large_file": file_size > LARGE_FILE_SIZE
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"处理文件失败: {str(e)}", exc_info=True)
        raise HTTPException(500, f"处理失败: {str(e)}")
        
    finally:
        if cad_service:
            cad_service.cleanup()
        
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()


async def _save_entities_to_db(cad_service: CADService, file_id: int, db: Session):
    """分批保存实体到数据库"""
    BATCH_SIZE = 1000
    batch = []
    
    logger.info("开始保存实体到数据库...")
    
    for entity in cad_service.modelspace:
        entity_data = cad_service._parse_entity(entity)
        if entity_data:
            batch.append(CADEntity(
                cad_file_id=file_id,
                entity_type=entity_data['type'],
                layer=entity_data['properties'].get('layer'),
                geometry=json.dumps(entity_data['geometry']),
                properties=json.dumps(entity_data['properties'])
            ))
            
            if len(batch) >= BATCH_SIZE:
                db.bulk_save_objects(batch)
                db.commit()
                logger.info(f"已保存 {len(batch)} 个实体")
                batch = []
    
    # 保存剩余的
    if batch:
        db.bulk_save_objects(batch)
        db.commit()
        logger.info(f"最后保存 {len(batch)} 个实体")


@router.get("/files", summary="获取所有CAD文件列表")
async def get_cad_files(
    skip: int = Query(0, ge=0, description="跳过的记录数"),
    limit: int = Query(100, ge=1, le=1000, description="返回的最大记录数"),
    db: Session = Depends(get_db)
):
    """
    获取所有已上传的CAD文件列表
    """
    # 查询总数
    total = db.query(CADFile).count()
    
    # 分页查询
    files = db.query(CADFile)\
        .order_by(CADFile.upload_time.desc())\
        .offset(skip)\
        .limit(limit)\
        .all()
    
    # 构建返回数据
    result = []
    for file in files:
        # 统计图层数
        layer_count = db.query(CADLayer).filter(
            CADLayer.cad_file_id == file.id
        ).count()
        
        # 统计实体数
        entity_count = db.query(CADEntity).filter(
            CADEntity.cad_file_id == file.id
        ).count()
        
        result.append({
            "id": file.id,
            "filename": file.filename,
            "file_size": file.file_size,
            "upload_time": file.upload_time.isoformat(),
            "layer_count": layer_count,
            "entity_count": entity_count,
            "conversion_status": "success"  # 假设上传成功即转换成功
        })
    
    return result



@router.get("/files/{file_id}/layers/{layer_name}", summary="获取指定图层数据")
async def get_layer_data(
    file_id: int,
    layer_name: str,
    limit: int = Query(1000, ge=1, le=5000, description="每页数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
    db: Session = Depends(get_db)
):
    """
    分页获取指定图层的GeoJSON数据
    """
    # 查询总数
    total = db.query(CADEntity).filter(
        CADEntity.cad_file_id == file_id,
        CADEntity.layer == layer_name
    ).count()
    
    # 分页查询
    entities = db.query(CADEntity).filter(
        CADEntity.cad_file_id == file_id,
        CADEntity.layer == layer_name
    ).limit(limit).offset(offset).all()
    
    # 构建GeoJSON
    features = []
    for entity in entities:
        features.append({
            "type": "Feature",
            "geometry": json.loads(entity.geometry),
            "properties": json.loads(entity.properties)
        })
    
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + limit < total
        }
    }


@router.get("/files/{file_id}/layers", summary="获取文件的所有图层")
async def get_file_layers(
    file_id: int,
    db: Session = Depends(get_db)
):
    """
    获取CAD文件的图层列表
    """
    layers = db.query(CADLayer).filter(
        CADLayer.cad_file_id == file_id
    ).all()
    
    return {
        "file_id": file_id,
        "layers": [
            {
                "name": layer.layer_name,
                "count": layer.entity_count,
                "color": layer.color
            }
            for layer in layers
        ]
    }


@router.get("/files/{file_id}/bounds", summary="获取文件边界")
async def get_file_bounds(
    file_id: int,
    db: Session = Depends(get_db)
):
    """
    获取CAD文件的边界范围
    """
    cad_file = db.query(CADFile).filter(CADFile.id == file_id).first()
    
    if not cad_file:
        raise HTTPException(404, "文件不存在")
    
    return {
        "file_id": file_id,
        "bounds": json.loads(cad_file.bounds),
        "statistics": json.loads(cad_file.statistics)
    }

@router.delete("/files/{file_id}", summary="删除CAD文件")
async def delete_cad_file(
    file_id: int,
    db: Session = Depends(get_db)
):
    """
    删除指定的CAD文件及其所有相关数据（图层、实体）
    """
    # 检查文件是否存在
    cad_file = db.query(CADFile).filter(CADFile.id == file_id).first()
    
    if not cad_file:
        raise HTTPException(404, f"文件ID {file_id} 不存在")
    
    try:
        logger.info(f"开始删除CAD文件: {cad_file.filename} (ID: {file_id})")
        
        # 统计要删除的数据量
        layer_count = db.query(CADLayer).filter(CADLayer.cad_file_id == file_id).count()
        entity_count = db.query(CADEntity).filter(CADEntity.cad_file_id == file_id).count()
        
        # 删除实体（外键关联会自动删除，但我们显式删除以便记录日志）
        db.query(CADEntity).filter(CADEntity.cad_file_id == file_id).delete()
        logger.info(f"已删除 {entity_count} 个实体")
        
        # 删除图层
        db.query(CADLayer).filter(CADLayer.cad_file_id == file_id).delete()
        logger.info(f"已删除 {layer_count} 个图层")
        
        # 删除文件记录
        db.delete(cad_file)
        db.commit()
        
        logger.info(f"成功删除CAD文件: {cad_file.filename}")
        
        return {
            "message": "删除成功",
            "file_id": file_id,
            "filename": cad_file.filename,
            "deleted": {
                "layers": layer_count,
                "entities": entity_count
            }
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"删除文件失败: {str(e)}", exc_info=True)
        raise HTTPException(500, f"删除失败: {str(e)}")


@router.delete("/files", summary="批量删除CAD文件")
async def delete_cad_files_batch(
    file_ids: list[int],
    db: Session = Depends(get_db)
):
    """
    批量删除多个CAD文件
    """
    if not file_ids:
        raise HTTPException(400, "file_ids 不能为空")
    
    if len(file_ids) > 100:
        raise HTTPException(400, "单次最多删除100个文件")
    
    try:
        # 查询所有存在的文件
        existing_files = db.query(CADFile).filter(CADFile.id.in_(file_ids)).all()
        existing_ids = [f.id for f in existing_files]
        not_found_ids = [fid for fid in file_ids if fid not in existing_ids]
        
        if not existing_files:
            raise HTTPException(404, "没有找到任何指定的文件")
        
        logger.info(f"开始批量删除 {len(existing_files)} 个CAD文件")
        
        total_layers = 0
        total_entities = 0
        deleted_files = []
        
        for cad_file in existing_files:
            # 统计
            layer_count = db.query(CADLayer).filter(CADLayer.cad_file_id == cad_file.id).count()
            entity_count = db.query(CADEntity).filter(CADEntity.cad_file_id == cad_file.id).count()
            
            # 删除
            db.query(CADEntity).filter(CADEntity.cad_file_id == cad_file.id).delete()
            db.query(CADLayer).filter(CADLayer.cad_file_id == cad_file.id).delete()
            db.delete(cad_file)
            
            total_layers += layer_count
            total_entities += entity_count
            deleted_files.append({
                "id": cad_file.id,
                "filename": cad_file.filename,
                "layers": layer_count,
                "entities": entity_count
            })
        
        db.commit()
        
        logger.info(f"批量删除成功: {len(deleted_files)} 个文件, {total_layers} 个图层, {total_entities} 个实体")
        
        return {
            "message": "批量删除成功",
            "deleted_count": len(deleted_files),
            "not_found_ids": not_found_ids,
            "deleted_files": deleted_files,
            "summary": {
                "total_layers": total_layers,
                "total_entities": total_entities
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"批量删除失败: {str(e)}", exc_info=True)
        raise HTTPException(500, f"批量删除失败: {str(e)}")