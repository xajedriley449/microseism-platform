from fastapi import APIRouter

router = APIRouter()

@router.get("/timeseries")
def timeseries():
    # 返回简单示例数据
    return {"t": [1,2,3], "energy":[10,12,9]}
