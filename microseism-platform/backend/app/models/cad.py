from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Index, Float, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
from app.core.database import Base


class CADFile(Base):
    """CAD文件表"""
    __tablename__ = "cad_files"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    file_size = Column(Integer, comment="文件大小(bytes)")
    bounds = Column(Text, comment="边界范围JSON")
    statistics = Column(Text, comment="统计信息JSON")
    upload_time = Column(DateTime, default=datetime.now, comment="上传时间")
    
    # 关系
    layers = relationship("CADLayer", back_populates="cad_file", cascade="all, delete-orphan")
    entities = relationship("CADEntity", back_populates="cad_file", cascade="all, delete-orphan")


class CADLayer(Base):
    """CAD图层表"""
    __tablename__ = "cad_layers"
    
    id = Column(Integer, primary_key=True, index=True)
    cad_file_id = Column(Integer, ForeignKey("cad_files.id", ondelete="CASCADE"), nullable=False)
    layer_name = Column(String(255), nullable=False, index=True, comment="图层名称")
    entity_count = Column(Integer, default=0, comment="实体数量")
    color = Column(String(50), comment="图层颜色")
    
    # 关系
    cad_file = relationship("CADFile", back_populates="layers")
    
    # 索引
    __table_args__ = (
        Index('idx_cad_file_layer', 'cad_file_id', 'layer_name'),
    )


class CADEntity(Base):
    """CAD实体表"""
    __tablename__ = "cad_entities"
    
    id = Column(Integer, primary_key=True, index=True)
    cad_file_id = Column(Integer, ForeignKey("cad_files.id", ondelete="CASCADE"), nullable=False, index=True)
    entity_type = Column(String(50), index=True, comment="实体类型(LINE/CIRCLE/ARC等)")
    layer = Column(String(255), index=True, comment="所属图层")
    geometry = Column(Text, comment="GeoJSON geometry")
    properties = Column(Text, comment="属性JSON")
    
    # 用于空间查询的边界框(可选，用于优化查询)
    min_x = Column(Float)
    min_y = Column(Float)
    max_x = Column(Float)
    max_y = Column(Float)
    
    # 关系
    cad_file = relationship("CADFile", back_populates="entities")
    
    # 复合索引
    __table_args__ = (
        Index('idx_file_layer', 'cad_file_id', 'layer'),
        Index('idx_file_type', 'cad_file_id', 'entity_type'),
        Index('idx_bbox', 'min_x', 'min_y', 'max_x', 'max_y'),
    )


class Workface(Base):
    """煤矿工作面模型"""
    __tablename__ = "workfaces"
    
    id = Column(String(36), primary_key=True, index=True)
    name = Column(String(100), nullable=False, comment="工作面名称")
    type = Column(String(50), default="工作面", comment="工作面类型")
    description = Column(Text, comment="描述")
    
    # CAD 文件信息
    cad_filename = Column(String(255), comment="原始 CAD 文件名")
    cad_filepath = Column(String(500), comment="CAD 文件路径")
    
    # GeoJSON 数据
    geojson_data = Column(JSON, comment="转换后的 GeoJSON 数据")
    
    # 元数据
    layer_count = Column(Integer, default=0, comment="图层数量")
    entity_count = Column(Integer, default=0, comment="实体数量")
    
    # 时间戳
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())