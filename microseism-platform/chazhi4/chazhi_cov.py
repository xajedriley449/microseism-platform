from __future__ import annotations

import os
import pandas as pd
import numpy as np

from utils_cov import (
	generate_multi_factor_comparison,
	load_csv,
	process_with_image_interpolation,
	process_with_interpolation_factor,
	save_csv,
	normalize_df_minmax,
	# 使用彩虹+最大值覆盖版本（CUDA优先）
	plot_tx_ty_tz_rainbow_max,
	# 新增：纵向拼接图片
	concat_images_vertical,
	save_gray_img,
)

def main():
    # 源数据（gb2312）与输出目录
    src = r"e:/develop/microseism-platform/chazhi4/data/7303_xyzet_rotated.csv"
    src2 = r"e:/develop/microseism-platform/chazhi4/data/7303_all.csv"
    distance_path = r"script_calculate_distance/result/point_distances.csv"  # 新增
    base_output_dir = r"e:/develop/microseism-platform/chazhi4/output_cov"
    os.makedirs(base_output_dir, exist_ok=True)

    df = load_csv(src)
    
    # 在归一化前对能量做log10压缩，抑制超大能量影响
    if "e" in df.columns:
        df["e"] = pd.to_numeric(df["e"], errors="coerce")
        df["e"] = np.log10(1.0 + df["e"].clip(lower=0.0))

    # 读取 distance_to_nearest_line 数据
    distance_df = pd.read_csv(distance_path)
    if "distance_to_nearest_line" not in distance_df.columns:
        raise ValueError("distance_to_nearest_line 数据缺失")
    
    # 将 distance_to_nearest_line 与原始数据对齐
    df["distance_to_nearest_line"] = distance_df["distance_to_nearest_line"]

    # 仅保留关心的列（存在才归一化）
    target_cols = [c for c in ["x", "y", "z", "e", "distance_to_nearest_line"] if c in df.columns]

    # 归一化
    df_norm, stats = normalize_df_minmax(df, target_cols)
    
    # 读取（gb2312）
    df2 = load_csv(src2, encoding="gb2312")

    # 解析 日期 + 时间 => datetime对象
    if not {"日期", "时间"}.issubset(df2.columns):
        raise ValueError("源数据缺少'日期'或'时间'列。")
    df2["日期"] = df2["日期"].astype(str).str.strip()
    df2["时间"] = df2["时间"].astype(str).str.strip()
    dt = pd.to_datetime(df2["日期"] + " " + df2["时间"], errors="coerce")
    df = df_norm[~dt.isna()].copy()
    df["_date"] = dt.dt.strftime("%Y-%m-%d")
    df["_datetime"] = dt  # 保留完整datetime
    
    # 验证必要列
    req_cols = {"x", "y", "z", "e", "t", "distance_to_nearest_line"}
    missing = req_cols - set(df.columns)
    if missing:
        raise ValueError(f"缺少列: {missing}")
    
    # ==================== 配置插值因子列表 ====================
    interpolation_factors = [1, 2]  # 可扩展：[1, 2, 3, 4, 6, 8, 12, 24]
    
    print(f"\n{'='*60}")
    print(f"开始批量处理，插值因子: {interpolation_factors}")
    print(f"{'='*60}\n")
    
    # 逐个插值因子处理
    for factor in interpolation_factors:
        try:
            process_with_image_interpolation(df, factor, base_output_dir)  # 修改：调用新函数
        except Exception as e:
            print(f"\n处理插值因子 {factor} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*60}")
    print(f"所有插值因子处理完成！")
    print(f"结果保存在: {base_output_dir}")
    print(f"{'='*60}")
    
    # ==================== 生成多因子对比图 ====================
    print("\n生成多因子SSIM对比图...")
    try:
        generate_multi_factor_comparison(interpolation_factors, base_output_dir)
    except Exception as e:
        print(f"生成对比图时出错: {e}")
    

if __name__ == "__main__":
	main()