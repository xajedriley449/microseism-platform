"""在这里修改参数。相对路径均相对于 chazhi 文件夹。"""
START = "2022-01-01"
END_EXCLUSIVE = "2022-07-01"
WINDOW_HOURS = 72
STEP_HOURS = 24
# 各视图的二维标准差，依次是横轴、纵轴，单位 m。初始值待用户对照选优。
BANDWIDTH_M = {"XY": (45, 30), "XZ": (45, 20), "YZ": (30, 20)}
CUTOFF_SIGMA = 3
INSIDE_ONLY = True  # 与 HTML 原始落格保持相同事件纳入规则。域外原始行仍保存在 CSV。
OUTPUT_DIR = "output_2022H1"
DPI = 150
GAMMA = 0.35
FIELD_ALPHA = 0.85
LAYER_ALPHA = 0.18
SHOW_OBSERVED_POINTS = True
SAVE_ARRAYS = True
# None 为每个面板单独自适应上限，跨日比较须读色标。可以设成固定正值。
COLOR_MAX = {"count": None, "energy": None}
