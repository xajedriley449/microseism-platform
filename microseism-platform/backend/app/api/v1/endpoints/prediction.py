from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from typing import Optional
from ....schemas.prediction import PredictionFramesResponse, PredictionRequest
from ....services.prediction_service import PredictionService

router = APIRouter()
service = PredictionService()

@router.get("/frames", response_model=PredictionFramesResponse)
async def get_prediction_frames(
    view_type: str = Query("tx_cov", description="视角类型: tx_cov, ty_cov, tz_cov"),
    start_date: Optional[str] = Query(None, description="开始日期 YYYY-MM-DD"),
    end_date: Optional[str] = Query(None, description="结束日期 YYYY-MM-DD")
):
    """获取预测图像帧序列"""
    try:
        original, predicted, combined, boundary = service.get_combined_frames(
            view_type=view_type,
            start_date=start_date,
            end_date=end_date
        )
        
        return PredictionFramesResponse(
            original_frames=original,
            predicted_frames=predicted,
            combined_frames=combined,
            boundary_index=boundary
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ✅ 修改这里：图像路径加上 view_type
@router.get("/image/{view_type}/{frame_type}/{filename}")
async def get_image(view_type: str, frame_type: str, filename: str):
    """获取图像文件"""
    try:
        image_path = service.get_image_path(view_type, frame_type, filename)
        
        if not image_path.exists():
            raise HTTPException(status_code=404, detail=f"Image not found: {filename}")
        
        return FileResponse(
            path=str(image_path),
            media_type="image/png",
            headers={
                "Cache-Control": "public, max-age=3600"
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/trigger")
async def trigger_prediction(request: PredictionRequest):
    """触发预测（预留接口）"""
    result = service.trigger_prediction(request.model_type)
    return result

# 导入并实例化新的服务
from ....services.prediction_service import TxyzPredictionService
txyz_service = TxyzPredictionService()

@router.get("/txyz/frames", response_model=PredictionFramesResponse)
async def get_txyz_prediction_frames(
    fusion_mode: str = Query("cov3", description="融合模式: cov3, e_data, t_cov1, xyz_cov2"),
    view_type: str = Query("tx", description="视角类型: tx, ty, tz, xy, xz, yz"),
    vis_type: str = Query("cdf_mapped_vis", description="可视化类型: cdf_mapped_vis, raw_interp_vis"),
    data_type: str = Query("e_data", description="原图数据源: e_data, t_cov1, xyz_cov2")
):
    """获取 txyz 架构下的预测图像帧序列 (包含8:2对齐)"""
    try:
        original, predicted, combined, boundary = txyz_service.get_txyz_frames(
            fusion_mode=fusion_mode,
            view_type=view_type,
            vis_type=vis_type,
            data_type=data_type
        )
        return PredictionFramesResponse(
            original_frames=original,
            predicted_frames=predicted,
            combined_frames=combined,
            boundary_index=boundary
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/txyz/image/input/{data_type}/{vis_type}/{view_type}/{filename}")
async def get_txyz_input_image(data_type: str, vis_type: str, view_type: str, filename: str):
    """获取输入原始图像文件"""
    try:
        image_path = txyz_service.get_input_image_path(data_type, vis_type, view_type, filename)
        if not image_path.exists():
            raise HTTPException(status_code=404, detail=f"Input image not found: {filename}")
        return FileResponse(str(image_path), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/txyz/image/output/{fusion_mode}/{view_type}/{vis_type}/{filename}")
async def get_txyz_output_image(fusion_mode: str, view_type: str, vis_type: str, filename: str):
    """获取输出预测图像文件"""
    try:
        image_path = txyz_service.get_output_image_path(fusion_mode, view_type, vis_type, filename)
        if not image_path.exists():
            raise HTTPException(status_code=404, detail=f"Output image not found: {filename}")
        return FileResponse(str(image_path), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
