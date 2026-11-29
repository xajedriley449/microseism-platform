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

# 读取指定日期的三张图
date_str = "2023-07-05"
img_tx = load_gray01(os.path.join("daily", "tx", f"{date_str}.png"))
img_ty = load_gray01(os.path.join("daily", "ty", f"{date_str}.png"))
img_tz = load_gray01(os.path.join("daily", "tz", f"{date_str}.png"))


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