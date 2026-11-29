from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import sys
import os
# 添加 utils.py 所在目录到 Python 搜索路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils import plot_xyzt_projections

def calculate_distance_to_line_segment(point, line_start, line_end):
    """
    计算点到线段的最短距离
    """
    line_vec = line_end - line_start
    point_vec = point - line_start
    line_len = np.dot(line_vec, line_vec)
    if line_len == 0:  # 线段的起点和终点相同
        return np.linalg.norm(point - line_start)
    t = np.dot(point_vec, line_vec) / line_len
    t = max(0, min(1, t))  # 限制 t 在 [0, 1] 范围内
    projection = line_start + t * line_vec
    return np.linalg.norm(point - projection)

def main():
    # 读取原始点数据
    points_path = 'data/7303_xyzet_rotated.csv'
    points_df = pd.read_csv(points_path)
    points = points_df[['x', 'y', 'z']].values

    # 读取线参数数据
    lines_path = 'script_find_t_points/result/line_parameters.csv'
    lines_df = pd.read_csv(lines_path)

    # 初始化存储最近距离的列表
    distances = []

    for point in points:
        min_distance = float('inf')  # 初始化为正无穷

        for _, line in lines_df.iterrows():
            # 获取线的端点
            line_start = np.array([line['x0'], line['y0'], line['z0']])
            t_min = line['t_min']
            t_max = line['t_max']
            line_end = line_start + (t_max - t_min) * np.array([0, 0, 1])  # 假设线段沿 z 轴延伸

            # 计算点到线段的距离
            distance = calculate_distance_to_line_segment(point, line_start, line_end)
            min_distance = min(min_distance, distance)

        distances.append(min_distance)

    # 将最近距离添加到原始点数据中
    points_df['distance_to_nearest_line'] = distances

    # 保存结果
    output_path = 'script_calculate_distance/result/point_distances.csv'
    points_df.to_csv(output_path, index=False)
    print(f"Distances saved to {output_path}")

    # 可视化最近距离
    fig, point_colors = plot_xyzt_projections(points_df, labels=points_df['distance_to_nearest_line'].values)
    
    # 显示图像
    plt.show()

if __name__ == "__main__":
    main()