import torch
print("PyTorch 版本:", torch.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("当前 GPU 设备数量:", torch.cuda.device_count())
    print("当前使用的 GPU 名称:", torch.cuda.get_device_name(0))

# CPU 上的矩阵乘法
x = torch.rand(3, 3)
y = torch.rand(3, 3)
print("CPU 计算结果:\n", x @ y)

# GPU 上的运算（仅当 CUDA 可用时）
if torch.cuda.is_available():
    x_gpu = x.cuda()
    y_gpu = y.cuda()
    print("GPU 计算结果:\n", x_gpu @ y_gpu)

import torchvision
print("torchvision 版本:", torchvision.__version__)

import torchaudio
print("torchaudio 版本:", torchaudio.__version__)