import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取数据
df = pd.read_csv('script_find_t_points/result/ransac_results.csv')
df = pd.read_csv('script_find_t_points/result/7303_stable_line_point.csv')


# 创建子图网格
fig, axes = plt.subplots(3, 3, figsize=(15, 18))
fig.suptitle('RANSAC Results Visualization', fontsize=16)

# 1. XY散点图
axes[0,0].scatter(df['x'], df['y'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[0,0].set_title('X-Y Projection')
axes[0,0].set_xlabel('X')
axes[0,0].set_ylabel('Y')

# 2. XZ散点图
axes[0,1].scatter(df['x'], df['z'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[0,1].set_title('X-Z Projection')
axes[0,1].set_xlabel('X')
axes[0,1].set_ylabel('Z')

# 3. YZ散点图
axes[0,2].scatter(df['y'], df['z'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[0,2].set_title('Y-Z Projection')
axes[0,2].set_xlabel('Y')
axes[0,2].set_ylabel('Z')

#----------------------------------------------------------------------
# 4. T-X散点图
axes[1,0].scatter(df['t'], df['x'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[1,0].set_title('T-X Projection')
axes[1,0].set_xlabel('Time')
axes[1,0].set_ylabel('X')

# 5. T-Y散点图
axes[1,1].scatter(df['t'], df['y'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[1,1].set_title('T-Y Projection')
axes[1,1].set_xlabel('Time')
axes[1,1].set_ylabel('Y')

# 6. T-Z散点图
axes[1,2].scatter(df['t'], df['z'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[1,2].set_title('T-Z Projection')
axes[1,2].set_xlabel('Time')
axes[1,2].set_ylabel('Z')

# 7. 时间-能量序列
axes[2,0].scatter(df['t'], df['e'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[2,0].set_title('Time-Energy Series')
axes[2,0].set_xlabel('Time')
axes[2,0].set_ylabel('Energy')
#----------------------------------------------------------------------

# 4. 时间序列图
axes[2,1].scatter(df['t'], df['e'], c=df['final_cluster'], cmap='tab20', alpha=0.6)
axes[2,1].set_title('Time-Energy Series')
axes[2,1].set_xlabel('Time')
axes[2,1].set_ylabel('Energy')

# 5. 类别统计
cluster_counts = df['final_cluster'].value_counts()
axes[2,2].bar(cluster_counts.index.astype(str), cluster_counts.values)
axes[2,2].set_title('Cluster Distribution')
axes[2,2].set_xlabel('Cluster')
axes[2,2].set_ylabel('Count')

# # 6. 能量分布
# sns.boxplot(x='final_cluster', y='e', data=df, ax=axes[2,1])
# axes[3,0].set_title('Energy Distribution by Cluster')
# axes[3,0].set_xlabel('Cluster')
# axes[3,0].set_ylabel('Energy')

plt.tight_layout()
plt.show()

# 打印基本统计信息
print("\n类别统计:")
print(cluster_counts)
print("\n每类平均能量:")
print(df.groupby('final_cluster')['e'].mean())