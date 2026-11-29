from pathlib import Path
from typing import List, Tuple, Optional
from datetime import datetime, timedelta
from ..schemas.prediction import ImageFrameInfo

class PredictionService:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent.parent.parent / "chazhi4"
        
        self.view_configs = {
            "tx_cov": {
                "original_dir": self.base_dir / "output_cov" / "ssim_2" / "daily" / "tx_cov",
                "predicted_dir": self.base_dir / "output_cov" / "tx_prediction_ssim_2" / "predictions"
            },
            "ty_cov": {
                "original_dir": self.base_dir / "output_cov" / "ssim_2" / "daily" / "ty_cov",
                "predicted_dir": self.base_dir / "output_cov" / "ty_prediction_ssim_2" / "predictions"
            },
            "tz_cov": {
                "original_dir": self.base_dir / "output_cov" / "ssim_2" / "daily" / "tz_cov",
                "predicted_dir": self.base_dir / "output_cov" / "tz_prediction_ssim_2" / "predictions"
            }
        }
        
        # ✅ 添加初始化日志
        print(f"\n{'='*60}")
        print(f"[PredictionService] 初始化完成")
        print(f"Base directory: {self.base_dir.absolute()}")
        print(f"Base directory exists: {self.base_dir.exists()}")
        print(f"{'='*60}\n")
        
        for view, config in self.view_configs.items():
            orig_exists = config['original_dir'].exists()
            pred_exists = config['predicted_dir'].exists()
            
            print(f"[{view.upper()}] 原始目录: {orig_exists}")
            print(f"  路径: {config['original_dir']}")
            if orig_exists:
                count = len(list(config['original_dir'].glob("*_orig.png")))
                print(f"  文件数: {count}")
            
            print(f"[{view.upper()}] 预测目录: {pred_exists}")
            print(f"  路径: {config['predicted_dir']}")
            if pred_exists:
                count = len(list(config['predicted_dir'].glob("frame_*.png")))
                print(f"  文件数: {count}")
            print()
    
    def get_original_frames(self, view_type: str = "tx_cov", start_date: str = None, end_date: str = None) -> List[ImageFrameInfo]:
        """获取原始图像帧列表"""
        print(f"\n[get_original_frames] 请求视角: {view_type}")
        
        if view_type not in self.view_configs:
            raise ValueError(f"Unsupported view type: {view_type}")
        
        original_dir = self.view_configs[view_type]["original_dir"]
        print(f"[get_original_frames] 目录路径: {original_dir}")
        print(f"[get_original_frames] 目录存在: {original_dir.exists()}")
        
        if not original_dir.exists():
            print(f"[WARNING] Original directory not found: {original_dir}")
            return []
        
        all_files = sorted(original_dir.glob("*_orig.png"))
        print(f"[get_original_frames] 找到文件数: {len(all_files)}")
        
        # ✅ 打印前3个文件路径
        for i, f in enumerate(all_files[:3]):
            print(f"  文件 {i}: {f.name} (绝对路径: {f.absolute()})")
        
        frames = []
        for idx, file_path in enumerate(all_files):
            date_str = file_path.stem.replace("_orig", "")
            
            if start_date and date_str < start_date:
                continue
            if end_date and date_str > end_date:
                continue
            
            url = f"/api/v1/prediction/image/{view_type}/original/{file_path.name}"
            frames.append(ImageFrameInfo(
                filename=file_path.name,
                date=date_str,
                frame_type="original",
                index=idx,
                url=url
            ))
        
        print(f"[get_original_frames] 返回帧数: {len(frames)}\n")
        return frames
    
    def get_predicted_frames(self, view_type: str = "tx_cov", last_original_date: str = None) -> List[ImageFrameInfo]:
        """获取预测图像帧列表（只要奇数编号）"""
        print(f"\n[get_predicted_frames] 请求视角: {view_type}")
        
        if view_type not in self.view_configs:
            raise ValueError(f"Unsupported view type: {view_type}")
        
        predicted_dir = self.view_configs[view_type]["predicted_dir"]
        print(f"[get_predicted_frames] 目录路径: {predicted_dir}")
        print(f"[get_predicted_frames] 目录存在: {predicted_dir.exists()}")
        
        if not predicted_dir.exists():
            print(f"[WARNING] Predicted directory not found: {predicted_dir}")
            return []
        
        all_files = sorted(predicted_dir.glob("frame_*.png"))
        print(f"[get_predicted_frames] 找到所有文件数: {len(all_files)}")
        
        odd_frames = [f for f in all_files if self._is_odd_frame(f.stem)]
        print(f"[get_predicted_frames] 奇数帧数: {len(odd_frames)}")
        
        # ✅ 打印前3个文件路径
        for i, f in enumerate(odd_frames[:3]):
            print(f"  文件 {i}: {f.name} (绝对路径: {f.absolute()})")
        
        frames = []
        if last_original_date:
            base_date = datetime.strptime(last_original_date, "%Y-%m-%d")
        else:
            base_date = datetime.now()
        
        for idx, file_path in enumerate(odd_frames):
            pred_date = base_date + timedelta(days=idx + 1)
            date_str = pred_date.strftime("%Y-%m-%d")
            
            url = f"/api/v1/prediction/image/{view_type}/predicted/{file_path.name}"
            frames.append(ImageFrameInfo(
                filename=file_path.name,
                date=date_str,
                frame_type="predicted",
                index=idx,
                url=url
            ))
        
        print(f"[get_predicted_frames] 返回帧数: {len(frames)}\n")
        return frames
    
    def _is_odd_frame(self, stem: str) -> bool:
        """判断是否为奇数编号的帧"""
        try:
            num = int(stem.split("_")[-1])
            return num % 2 == 1
        except:
            return False
    
    def get_combined_frames(self, view_type: str = "tx_cov", start_date: str = None, end_date: str = None) -> Tuple[List[ImageFrameInfo], List[ImageFrameInfo], List[ImageFrameInfo], int]:
        """获取组合的图像帧序列"""
        print(f"\n{'='*60}")
        print(f"[get_combined_frames] 开始处理视角: {view_type}")
        print(f"  时间范围: {start_date or '不限'} ~ {end_date or '不限'}")
        print(f"{'='*60}")
        
        original_frames = self.get_original_frames(view_type, start_date, end_date)
        
        if not original_frames:
            print(f"[get_combined_frames] {view_type} 没有原始帧\n")
            return [], [], [], 0
        
        last_original_date = original_frames[-1].date
        predicted_frames = self.get_predicted_frames(view_type, last_original_date)
        
        combined_frames = original_frames + predicted_frames
        boundary_index = len(original_frames)
        
        print(f"[get_combined_frames] {view_type} 统计:")
        print(f"  原始帧: {len(original_frames)}")
        print(f"  预测帧: {len(predicted_frames)}")
        print(f"  总帧数: {len(combined_frames)}")
        print(f"  分界索引: {boundary_index}\n")
        
        return original_frames, predicted_frames, combined_frames, boundary_index
    
    def get_image_path(self, view_type: str, frame_type: str, filename: str) -> Path:
        """获取图像文件的实际路径"""
        print(f"\n[get_image_path] 请求: view_type={view_type}, frame_type={frame_type}, filename={filename}")
        
        if view_type not in self.view_configs:
            raise ValueError(f"Unsupported view type: {view_type}")
        
        config = self.view_configs[view_type]
        
        if frame_type == "original":
            path = config["original_dir"] / filename
        elif frame_type == "predicted":
            path = config["predicted_dir"] / filename
        else:
            raise ValueError(f"Unknown frame_type: {frame_type}")
        
        print(f"[get_image_path] 文件路径: {path}")
        print(f"[get_image_path] 文件存在: {path.exists()}\n")
        
        return path
    
    def trigger_prediction(self, model_type: str = "tx_cov") -> dict:
        """触发预测模型运行（预留接口）"""
        return {
            "status": "pending",
            "message": "预测功能暂未启用",
            "model_type": model_type
        }

class TxyzPredictionService:
    def __init__(self):
        # 基础目录为 chazhi_7303
        self.base_dir = Path(__file__).parent.parent.parent.parent / "chazhi_7303"
        self.input_base = self.base_dir / "input_txyz"
        self.output_base = self.base_dir / "output_txyz"
        
    def get_input_image_path(self, data_type: str, vis_type: str, view_type: str, filename: str) -> Path:
        """获取输入原始图像的路径"""
        path = self.input_base / data_type / vis_type / view_type / filename
        return path

    def get_output_image_path(self, fusion_mode: str, view_type: str, vis_type: str, filename: str) -> Path:
        """获取输出预测图像的路径"""
        folder_name = f"{view_type}_pred_npy_convlstm"
        path = self.output_base / fusion_mode / folder_name / "predictions" / vis_type / filename
        return path

    def get_txyz_frames(self, fusion_mode: str, view_type: str, vis_type: str, data_type: str) -> Tuple[List[ImageFrameInfo], List[ImageFrameInfo], List[ImageFrameInfo], int]:
        """获取并对齐原始和预测图像帧序列"""
        input_dir = self.input_base / data_type / vis_type / view_type
        folder_name = f"{view_type}_pred_npy_convlstm"
        output_dir = self.output_base / fusion_mode / folder_name / "predictions" / vis_type

        # 1. 获取所有原始图像并按文件名（日期）排序
        if not input_dir.exists():
            return [], [], [], 0
            
        orig_files = sorted(list(input_dir.glob("*.png")))
        if not orig_files:
            return [], [], [], 0

        # 2. 计算 8:2 切分点
        total_orig = len(orig_files)
        split_idx = int(total_orig * 0.8)

        # 3. 构建原始帧列表
        original_frames = []
        for i, f in enumerate(orig_files):
            date_str = f.stem  # e.g., '2023-07-05_00'
            url = f"/api/v1/prediction/txyz/image/input/{data_type}/{vis_type}/{view_type}/{f.name}"
            original_frames.append(ImageFrameInfo(
                filename=f.name,
                date=date_str,
                frame_type="original",
                index=i,
                url=url
            ))

        # 4. 获取所有预测图像并按文件名排序
        predicted_frames = []
        if output_dir.exists():
            pred_files = sorted(list(output_dir.glob("pred_frame_*.png")))
            
            # 5. 将预测图与后 20% 的时间标签对齐
            for i, f in enumerate(pred_files):
                # 尝试从后 20% 原图中提取对应的日期标签
                if split_idx + i < total_orig:
                    mapped_date = orig_files[split_idx + i].stem
                else:
                    # 如果预测序列比后20%长（一般不会），生成兜底日期
                    mapped_date = f"future_{i}"

                url = f"/api/v1/prediction/txyz/image/output/{fusion_mode}/{view_type}/{vis_type}/{f.name}"
                predicted_frames.append(ImageFrameInfo(
                    filename=f.name,
                    date=mapped_date,
                    frame_type="predicted",
                    index=i,
                    url=url
                ))

        # 6. 构建混合序列（前80%原图 + 预测图）
        train_frames = original_frames[:split_idx]
        combined_frames = train_frames + predicted_frames

        return original_frames, predicted_frames, combined_frames, split_idx
