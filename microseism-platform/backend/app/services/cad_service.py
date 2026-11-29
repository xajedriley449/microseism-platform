import ezdxf
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import math
import subprocess
import platform
import shutil
import tempfile

logger = logging.getLogger(__name__)

class CADService:
    """CAD图纸解析服务 - 支持DXF/DWG格式"""
    
    # ODA FileConverter 路径配置（如果已安装）
    ODA_CONVERTER_PATHS = {
        "Windows": r"C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe",
        "Linux": "/usr/bin/ODAFileConverter",
        "Darwin": "/Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter"
    }
    
    def __init__(self, cad_file_path: str):
        """
        初始化CAD服务
        
        Args:
            cad_file_path: CAD文件路径
        """
        file_path = Path(cad_file_path)
        self.original_path = cad_file_path
        self.converted_dxf = None  # 记录转换后的临时文件
        
        # ✅ 如果是DWG文件，先尝试转换
        if file_path.suffix.lower() == '.dwg':
            logger.info(f"检测到DWG文件: {file_path.name}")
            
            # 方法1: 尝试使用ezdxf的recover模块
            dxf_path = self._try_recover_dwg(cad_file_path)
            
            # 方法2: 如果recover失败，尝试ODA转换
            if not dxf_path:
                dxf_path = self._try_oda_convert(cad_file_path)
            
            # 如果转换成功，使用转换后的DXF
            if dxf_path:
                cad_file_path = dxf_path
                self.converted_dxf = dxf_path
                logger.info(f"DWG已转换为DXF: {dxf_path}")
            else:
                # 转换失败，抛出详细错误
                raise ValueError(
                    "DWG文件解析失败。解决方案：\n"
                    "1. 推荐：在AutoCAD中将文件另存为DXF格式\n"
                    "   (文件 → 另存为 → AutoCAD 2018 DXF)\n"
                    "2. 或安装ODA File Converter工具\n"
                    "   (https://www.opendesign.com/guestfiles/oda_file_converter)\n"
                    "3. 或使用在线转换工具: https://convertio.co/zh/dwg-dxf/"
                )
        
        # 加载DXF文件
        try:
            self.doc = ezdxf.readfile(cad_file_path)
            self.modelspace = self.doc.modelspace()
            logger.info(f"成功加载CAD文件: {cad_file_path}")
        except Exception as e:
            logger.error(f"CAD文件加载失败: {e}")
            # 清理临时文件
            if self.converted_dxf and Path(self.converted_dxf).exists():
                Path(self.converted_dxf).unlink()
            raise ValueError(f"无法读取CAD文件: {str(e)}")
    
    def _try_recover_dwg(self, dwg_path: str) -> Optional[str]:
        """
        方法1: 使用ezdxf.recover尝试读取DWG
        
        Args:
            dwg_path: DWG文件路径
        
        Returns:
            成功返回转换后的DXF路径，失败返回None
        """
        try:
            logger.info("尝试使用ezdxf.recover读取DWG...")
            import ezdxf.recover
            
            # 尝试恢复DWG文件
            doc, auditor = ezdxf.recover.readfile(dwg_path)
            
            if auditor.has_errors:
                logger.warning(f"DWG文件存在 {len(auditor.errors)} 个错误")
                for error in auditor.errors[:3]:  # 只显示前3个错误
                    logger.warning(f"  - {error}")
            
            # 创建临时DXF文件
            temp_dir = Path(tempfile.gettempdir())
            dxf_name = Path(dwg_path).stem + "_converted.dxf"
            dxf_path = temp_dir / dxf_name
            
            # 保存为DXF
            doc.saveas(str(dxf_path))
            logger.info(f"✅ ezdxf.recover转换成功: {dxf_path}")
            return str(dxf_path)
            
        except Exception as e:
            logger.warning(f"ezdxf.recover转换失败: {e}")
            return None
    
    def _try_oda_convert(self, dwg_path: str) -> Optional[str]:
        """
        方法2: 使用ODA File Converter转换DWG
        
        Args:
            dwg_path: DWG文件路径
        
        Returns:
            成功返回转换后的DXF路径，失败返回None
        """
        try:
            # 查找ODA转换工具
            converter_path = self._find_oda_converter()
            if not converter_path:
                logger.info("未找到ODA File Converter，跳过此方法")
                return None
            
            logger.info(f"使用ODA Converter: {converter_path}")
            
            # 准备输出目录
            input_dir = Path(dwg_path).parent
            output_dir = input_dir / "oda_converted"
            output_dir.mkdir(exist_ok=True)
            
            # ODA转换命令
            # 格式: ODAFileConverter "输入目录" "输出目录" "版本" "格式" "递归" "审计" [文件过滤]
            cmd = [
                str(converter_path),
                str(input_dir),
                str(output_dir),
                "ACAD2018",  # 输出DXF版本
                "DXF",       # 输出格式
                "0",         # 不递归子目录
                "1"          # 启用审计
            ]
            
            # 执行转换
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(input_dir)
            )
            
            if result.returncode == 0:
                # 查找转换后的DXF文件
                dxf_file = output_dir / Path(dwg_path).with_suffix('.dxf').name
                if dxf_file.exists():
                    logger.info(f"✅ ODA转换成功: {dxf_file}")
                    return str(dxf_file)
                else:
                    logger.warning(f"ODA转换完成但未找到输出文件: {dxf_file}")
            else:
                logger.warning(f"ODA转换失败 (code {result.returncode}): {result.stderr}")
            
            return None
            
        except FileNotFoundError:
            logger.warning("ODA File Converter未安装")
            return None
        except subprocess.TimeoutExpired:
            logger.error("ODA转换超时（>60秒）")
            return None
        except Exception as e:
            logger.error(f"ODA转换异常: {e}")
            return None
    
    def _find_oda_converter(self) -> Optional[str]:
        """查找系统中的ODA File Converter"""
        system = platform.system()
        
        # 1. 检查默认安装路径
        default_path = self.ODA_CONVERTER_PATHS.get(system)
        if default_path and Path(default_path).exists():
            return default_path
        
        # 2. 检查环境变量PATH
        converter_name = "ODAFileConverter.exe" if system == "Windows" else "ODAFileConverter"
        if shutil.which(converter_name):
            return shutil.which(converter_name)
        
        # 3. Windows特定路径搜索
        if system == "Windows":
            possible_paths = [
                r"C:\Program Files\ODA\ODAFileConverter 24.12.0\ODAFileConverter.exe",
                r"C:\Program Files (x86)\ODA\ODAFileConverter\ODAFileConverter.exe",
            ]
            for path in possible_paths:
                if Path(path).exists():
                    return path
        
        return None
    
    def cleanup(self):
        """清理转换产生的临时文件"""
        if self.converted_dxf and Path(self.converted_dxf).exists():
            try:
                Path(self.converted_dxf).unlink()
                logger.info(f"已清理临时DXF文件: {self.converted_dxf}")
            except Exception as e:
                logger.warning(f"清理临时文件失败: {e}")
    
    def to_geojson(self) -> Dict:
        """
        转换为GeoJSON格式（用于前端地图渲染）
        
        Returns:
            GeoJSON FeatureCollection
        """
        features = []
        entity_count = {"LINE": 0, "POLYLINE": 0, "CIRCLE": 0, "TEXT": 0, "OTHER": 0}
        
        for entity in self.modelspace:
            try:
                feature = self._parse_entity(entity)
                if feature:
                    features.append(feature)
                    entity_type = entity.dxftype()
                    if entity_type in entity_count:
                        entity_count[entity_type] += 1
                    else:
                        entity_count["OTHER"] += 1
            except Exception as e:
                logger.warning(f"跳过无法解析的实体 {entity.dxftype()}: {e}")
        
        logger.info(f"解析完成，实体统计: {entity_count}")
        
        return {
            "type": "FeatureCollection",
            "features": features,
            "metadata": {
                "entity_count": entity_count,
                "total_features": len(features)
            }
        }
    
    def _parse_entity(self, entity) -> Optional[Dict]:
        """
        解析单个CAD实体为GeoJSON Feature
        """
        entity_type = entity.dxftype()
        
        # 1. 解析直线
        if entity_type == 'LINE':
            return {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [float(entity.dxf.start.x), float(entity.dxf.start.y)],
                        [float(entity.dxf.end.x), float(entity.dxf.end.y)]
                    ]
                },
                "properties": {
                    "entity_type": "LINE",
                    "layer": entity.dxf.layer,
                    "color": entity.dxf.color
                }
            }
        
        # 2. 解析多段线
        elif entity_type in ['POLYLINE', 'LWPOLYLINE']:
            # LWPOLYLINE 使用 get_points()
            # POLYLINE 需要遍历 vertices
            if entity_type == 'LWPOLYLINE':
                points = list(entity.get_points())
            else:  # POLYLINE
                points = [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
            
            coords = [[float(p[0]), float(p[1])] for p in points]
            is_closed = entity.is_closed or (
                len(coords) > 2 and math.dist(coords[0], coords[-1]) < 1e-6
            )
            
            return {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon" if is_closed else "LineString",
                    "coordinates": [coords] if is_closed else coords
                },
                "properties": {
                    "entity_type": entity_type,
                    "layer": entity.dxf.layer,
                    "color": entity.dxf.color,
                    "is_closed": is_closed
                }
            }
        
        # 3. 解析圆形
        elif entity_type == 'CIRCLE':
            return {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        float(entity.dxf.center.x),
                        float(entity.dxf.center.y)
                    ]
                },
                "properties": {
                    "entity_type": "CIRCLE",
                    "layer": entity.dxf.layer,
                    "radius": float(entity.dxf.radius),
                    "circle_type": "center_point"
                }
            }
        
        # 4. 解析文本
        elif entity_type in ['TEXT', 'MTEXT']:
            insert_point = entity.dxf.insert
            text_content = entity.dxf.text if hasattr(entity.dxf, 'text') else str(entity)
            height = getattr(entity.dxf, 'height', 1.0)
            rotation = getattr(entity.dxf, 'rotation', 0)
            
            return {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [insert_point.x, insert_point.y]
                },
                "properties": {
                    "entity_type": entity_type,
                    "layer": entity.dxf.layer,
                    "color": entity.dxf.color,
                    "text": text_content,  # 🔑 关键：保存文字内容
                    "height": height,
                    "rotation": rotation,
                    "is_text": True  # 🔑 标记为文字实体
                }
            }
        
        return None
    
    def get_bounds(self) -> List[float]:
        """获取CAD图纸边界"""
        x_coords, y_coords = [], []
        
        for entity in self.modelspace:
            try:
                if hasattr(entity.dxf, 'start'):
                    x_coords.extend([entity.dxf.start.x, entity.dxf.end.x])
                    y_coords.extend([entity.dxf.start.y, entity.dxf.end.y])
                elif entity.dxftype() in ['POLYLINE', 'LWPOLYLINE']:
                    points = list(entity.get_points())
                    x_coords.extend([p[0] for p in points])
                    y_coords.extend([p[1] for p in points])
                elif entity.dxftype() == 'CIRCLE':
                    cx, cy, r = entity.dxf.center.x, entity.dxf.center.y, entity.dxf.radius
                    x_coords.extend([cx - r, cx + r])
                    y_coords.extend([cy - r, cy + r])
            except:
                continue
        
        return [
            min(x_coords) if x_coords else 0,
            min(y_coords) if y_coords else 0,
            max(x_coords) if x_coords else 100,
            max(y_coords) if y_coords else 100
        ]
    
    def get_layers(self) -> List[Dict]:
        """获取图层信息"""
        return [
            {
                "name": layer.dxf.name,
                "color": layer.dxf.color,
                "visible": not layer.is_off()
            }
            for layer in self.doc.layers
        ]
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        entity_types = {}
        for entity in self.modelspace:
            t = entity.dxftype()
            entity_types[t] = entity_types.get(t, 0) + 1
        
        return {
            "total_entities": len(self.modelspace),
            "entity_types": entity_types,
            "layer_count": len(list(self.doc.layers))
        }