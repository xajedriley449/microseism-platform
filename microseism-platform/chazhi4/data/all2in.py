import pandas as pd
from datetime import datetime

# 读取CSV文件
df = pd.read_csv('7303_in.csv')

# 转换date格式: 2023/7/5 -> 2023-07-05
df['date'] = pd.to_datetime(df['date'], format='%Y/%m/%d').dt.strftime('%Y-%m-%d')

# 转换time格式: 2:08:47 -> 02:08:47
def format_time(time_str):
    parts = time_str.split(':')
    # 补齐小时和分钟为两位数
    return ':'.join([part.zfill(2) for part in parts])

df['time'] = df['time'].apply(format_time)

# 保存修改后的数据
df.to_csv('7303_in.csv', index=False)

print("格式转换完成！")