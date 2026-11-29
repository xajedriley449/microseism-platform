from __future__ import annotations

import os
from typing import Iterable, List, Tuple, Dict, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

def load_csv(path: str, **read_csv_kwargs) -> pd.DataFrame:
    """读取CSV为DataFrame。"""
    defaults = dict(engine="c", encoding="utf-8")
    defaults.update(read_csv_kwargs or {})
    return pd.read_csv(path, **defaults)

def save_csv(df: pd.DataFrame, path: str, **to_csv_kwargs) -> None:
    """保存DataFrame为CSV。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    defaults = dict(index=False, encoding="utf-8")
    defaults.update(to_csv_kwargs or {})
    df.to_csv(path, **defaults)

def normalize_df_minmax(
    df: pd.DataFrame,
    columns: Iterable[str]
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """
    对指定列进行Min-Max归一化到[0,1]区间。
    返回：归一化后的副本，以及每列的min/max字典。
    """
    out = df.copy()
    stats: Dict[str, Dict[str, float]] = {}
    for col in columns:
        if col not in out.columns:
            continue
        col_values = pd.to_numeric(out[col], errors="coerce")
        cmin = float(np.nanmin(col_values))
        cmax = float(np.nanmax(col_values))
        den = (cmax - cmin)
        if den == 0 or np.isclose(den, 0.0):
            norm = np.zeros_like(col_values, dtype=float)
        else:
            norm = (col_values - cmin) / den
        out[col] = norm
        stats[col] = {"min": cmin, "max": cmax}
    return out, stats

def concat_images_vertical(image_paths: List[str], out_path: Optional[str] = None, bg_color=(255, 255, 255)) -> Image.Image:
    """将多张图片按给定顺序纵向拼接，保存到 out_path（可选），返回拼接后的PIL Image。"""
    images: List[Image.Image] = []
    for p in image_paths:
        try:
            im = Image.open(p).convert("RGB")
            images.append(im)
        except Exception:
            continue
    if not images:
        raise ValueError("没有可拼接的图像。")

    max_w = max(im.width for im in images)
    resized: List[Image.Image] = []
    total_h = 0
    for im in images:
        if im.width != max_w:
            new_h = int(im.height * (max_w / im.width))
            im = im.resize((max_w, new_h), Image.BILINEAR)
        resized.append(im)
        total_h += im.height

    canvas = Image.new("RGB", (max_w, total_h), bg_color)
    y = 0
    for im in resized:
        canvas.paste(im, (0, y))
        y += im.height

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        canvas.save(out_path)
    return canvas

def save_normalized_images(df: pd.DataFrame, daily_dir: str) -> None:
    """保存归一化后的微震能量图像到指定目录。"""
    energy_cols = ['e']  # 假设能量列名为 'e'
    normalized_df, _ = normalize_df_minmax(df, energy_cols)

    image_paths_tx = []
    image_paths_ty = []
    image_paths_tz = []

    for index, row in normalized_df.iterrows():
        t = row['t']
        x = row['x']
        y = row['y']
        z = row['z']
        e = row['e']

        # 生成图像
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, data, ylabel, title in zip(axes, [x, y, z], ['x', 'y', 'z'], ['t-x', 't-y', 't-z']):
            ax.imshow(np.full((10, 10, 3), e), aspect='auto')  # 生成纯图像
            ax.set_title(title)
            ax.axis('off')  # 关闭坐标轴

        plt.tight_layout()
        out_png = os.path.join(daily_dir, f"{t}.png")
        plt.savefig(out_png, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        image_paths_tx.append(out_png)
        image_paths_ty.append(out_png)
        image_paths_tz.append(out_png)

    # 拼接图像
    concat_images_vertical(image_paths_tx, os.path.join(daily_dir, 'tx', 'daily_concat.png'))
    concat_images_vertical(image_paths_ty, os.path.join(daily_dir, 'ty', 'daily_concat.png'))
    concat_images_vertical(image_paths_tz, os.path.join(daily_dir, 'tz', 'daily_concat.png'))