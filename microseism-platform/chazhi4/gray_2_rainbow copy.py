# 彩虹色映射
import os
from matplotlib import pyplot as plt
from utils2 import _rainbow_purple_to_red_cmap
import numpy as np
from PIL import Image

def load_gray01(path: str) -> np.ndarray:
    """读取灰度PNG为[0,1]浮点二维数组"""
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr

def downsample_horizontal(img: np.ndarray, factor: int, mode: str = "mean") -> np.ndarray:
    """仅沿宽度方向压缩，factor>1 时做分块池化(平均/最大/中位数)"""
    if factor <= 1:
        return img
    H, W = img.shape
    new_W = W // factor
    if new_W <= 0:
        return img
    trim = img[:, :new_W * factor]
    blk = trim.reshape(H, new_W, factor)
    if mode == "max":
        return blk.max(axis=2)
    if mode == "median":
        return np.median(blk, axis=2)
    return blk.mean(axis=2)

def auto_factor(img: np.ndarray, target_aspect: float = 4.0) -> int:
    """根据当前宽高比自动计算压缩因子，使(新宽/高)≈target_aspect"""
    H, W = img.shape
    cur = W / max(H, 1)
    if cur <= target_aspect:
        return 1
    return int(np.ceil(cur / target_aspect))

def wrap_long_image(img: np.ndarray, tile_w: int = 256, days_per_row: int = 10) -> np.ndarray:
    """将横向长图按每日块宽度折行排版为多行马赛克"""
    H, W = img.shape
    days = W // tile_w
    cols = min(days_per_row, max(days, 1))
    rows = int(np.ceil(days / cols)) if days else 1
    out = np.zeros((rows * H, cols * tile_w), dtype=img.dtype)
    for i in range(days):
        r, c = divmod(i, cols)
        out[r*H:(r+1)*H, c*tile_w:(c+1)*tile_w] = img[:, i*tile_w:(i+1)*tile_w]
    return out

# 读取拼接长图
img_tx_concat = load_gray01(os.path.join("daily", "img_tx_concat.png"))
img_ty_concat = load_gray01(os.path.join("daily", "img_ty_concat.png"))
img_tz_concat = load_gray01(os.path.join("daily", "img_tz_concat.png"))

# 方案A：自动缩短 t 轴（仅水平方向下采样），使显示更“不过分宽”
target_aspect = 0.1 # 0.1  # 目标宽高比，可调 2~6
fac_tx = auto_factor(img_tx_concat, target_aspect)
fac_ty = auto_factor(img_ty_concat, target_aspect)
fac_tz = auto_factor(img_tz_concat, target_aspect)

img_tx = downsample_horizontal(img_tx_concat, fac_tx, mode="mean")
img_ty = downsample_horizontal(img_ty_concat, fac_ty, mode="mean")
img_tz = downsample_horizontal(img_tz_concat, fac_tz, mode="mean")

# 可选方案B：
img_tx = img_tx_concat
img_ty = img_ty_concat
img_tz = img_tz_concat

cmap = _rainbow_purple_to_red_cmap()
	#cmap = 'viridis'

	# 显示
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, img, ylabel, title in [
		(axes[0], img_tx, "x", "t-x"),
		(axes[1], img_ty, "y", "t-y"),
		(axes[2], img_tz, "z", "t-z"),
	]:
		ax.imshow(img, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")
		ax.set_xlabel("t")
		ax.set_ylabel(ylabel)
		ax.set_title(title, fontsize=10)
		ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
if 1:  # show 修改：可控显示
		plt.show()