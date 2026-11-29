import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import glob
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# 新增：成对序列数据集（tx + tx_cov 同名对齐，作为双通道输入）
class PairedSequenceDataset(torch.utils.data.Dataset):
    def __init__(self, main_paths: list[str], cov_map: dict[str, str], seq_len: int, to_tensor=None):
        self.main_paths = main_paths  # tx 序列按时间排序后的完整帧列表
        self.cov_map = cov_map        # name->tx_cov 路径字典
        self.seq_len = seq_len
        self.to_tensor = to_tensor or transforms.ToTensor()

        # 仅保留两侧都存在的帧
        kept = []
        for p in self.main_paths:
            name = os.path.splitext(os.path.basename(p))[0]
            if name in self.cov_map:
                kept.append(p)
        self.main_paths = kept

    def __len__(self):
        # 需要能取到 idx..idx+seq_len 的输入，以及 idx+seq_len 的预测目标帧
        return max(0, len(self.main_paths) - self.seq_len)

    def _load_gray(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("L")
        return self.to_tensor(img)  # (1,H,W), 值域[0,1]

    def __getitem__(self, idx: int):
        # 输入序列
        seq_main = self.main_paths[idx: idx + self.seq_len]                    # tx
        seq_cov  = [self.cov_map[os.path.splitext(os.path.basename(p))[0]]     # tx_cov 同名对齐
                    for p in seq_main]

        frames = []
        for pm, pc in zip(seq_main, seq_cov):
            t_main = self._load_gray(pm)   # (1,H,W)
            t_cov  = self._load_gray(pc)   # (1,H,W)
            x = torch.cat([t_main, t_cov], dim=0)  # (2,H,W)
            frames.append(x)
        x_seq = torch.stack(frames, dim=0)  # (seq_len, 2, H, W)

        # 预测目标：下一帧的 tx（若你的任务不同可自行调整）
        target_idx = idx + self.seq_len
        y = self._load_gray(self.main_paths[target_idx])  # (1,H,W)

        return x_seq, y
    
class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1)
        mx  = F.adaptive_max_pool2d(x, 1)
        w = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * w

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn

class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, spatial_kernel: int = 7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x)
        x = self.sa(x)
        return x

# ==================== ConvLSTM Cell ====================

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        super(ConvLSTMCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias
        
        self.conv = nn.Conv2d(
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=4 * self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias
        )

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state
        combined = torch.cat([input_tensor, h_cur], dim=1)
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device),
            torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device)
        )


class ConvLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, num_layers, batch_first=False, bias=True, return_all_layers=False):
        super(ConvLSTM, self).__init__()
        
        self._check_kernel_size_consistency(kernel_size)
        kernel_size = self._extend_for_multilayer(kernel_size, num_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, num_layers)
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bias = bias
        self.return_all_layers = return_all_layers
        
        cell_list = []
        for i in range(self.num_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]
            cell_list.append(ConvLSTMCell(
                input_dim=cur_input_dim,
                hidden_dim=self.hidden_dim[i],
                kernel_size=self.kernel_size[i],
                bias=self.bias
            ))
        self.cell_list = nn.ModuleList(cell_list)

    def forward(self, input_tensor, hidden_state=None):
        if not self.batch_first:
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4)
        
        b, _, _, h, w = input_tensor.size()
        
        if hidden_state is None:
            hidden_state = self._init_hidden(batch_size=b, image_size=(h, w))
        
        layer_output_list = []
        last_state_list = []
        seq_len = input_tensor.size(1)
        cur_layer_input = input_tensor
        
        for layer_idx in range(self.num_layers):
            h, c = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h, c = self.cell_list[layer_idx](
                    input_tensor=cur_layer_input[:, t, :, :, :],
                    cur_state=[h, c]
                )
                output_inner.append(h)
            
            layer_output = torch.stack(output_inner, dim=1)
            cur_layer_input = layer_output
            layer_output_list.append(layer_output)
            last_state_list.append([h, c])
        
        if not self.return_all_layers:
            layer_output_list = layer_output_list[-1:]
            last_state_list = last_state_list[-1:]
        
        return layer_output_list, last_state_list

    def _init_hidden(self, batch_size, image_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(batch_size, image_size))
        return init_states

    @staticmethod
    def _check_kernel_size_consistency(kernel_size):
        if not (isinstance(kernel_size, tuple) or
                (isinstance(kernel_size, list) and all([isinstance(elem, tuple) for elem in kernel_size]))):
            raise ValueError('`kernel_size` must be tuple or list of tuples')

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        if not isinstance(param, list):
            param = [param] * num_layers
        return param


# ==================== 简单的预测模型 ====================

class SimpleConvLSTMPredictor(nn.Module):
    def __init__(self, input_channels=2, hidden_dim=64, num_layers=1):
        super(SimpleConvLSTMPredictor, self).__init__()
        self.in_ch = input_channels
        self.in_norm = nn.InstanceNorm2d(input_channels, affine=True)

        # 协变量融合：CBAM(通道+空间注意力)
        self.cbam = CBAM(input_channels, reduction=2, spatial_kernel=7)

        # 1x1融合层（保持原有轻量融合）
        self.fuse = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(input_channels),
            nn.SiLU(inplace=True),
        )

        self.convlstm = ConvLSTM(
            input_dim=input_channels,
            hidden_dim=hidden_dim,
            kernel_size=(3, 3),
            num_layers=num_layers,
            batch_first=True,
            bias=True,
            return_all_layers=False
        )
        self.output_conv = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, x):
        # x: [B, T, C(=2), H, W]
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        x = self.in_norm(x)
        # 用CBAM自适应融合主通道与协变量
        x = self.cbam(x)
        x = self.fuse(x)
        x = x.view(b, t, c, h, w)

        layer_output, last_state = self.convlstm(x)
        h_state = last_state[0][0]
        output = torch.sigmoid(self.output_conv(h_state))
        return output


# ==================== 数据集 ====================

class SequenceDataset(Dataset):
    def __init__(self, image_paths, seq_len=5):
        self.image_paths = image_paths
        self.seq_len = seq_len
    
    def __len__(self):
        return len(self.image_paths) - self.seq_len
    
    def __getitem__(self, idx):
        # 加载序列帧
        seq_frames = []
        for i in range(self.seq_len):
            img = Image.open(self.image_paths[idx + i]).convert('L')
            arr = np.array(img, dtype=np.float32) / 255.0
            seq_frames.append(arr)
        
        # 目标帧
        target_img = Image.open(self.image_paths[idx + self.seq_len]).convert('L')
        target = np.array(target_img, dtype=np.float32) / 255.0
        
        # 转tensor: [seq_len, 1, H, W]
        seq_tensor = torch.tensor(np.stack(seq_frames), dtype=torch.float32).unsqueeze(1)
        target_tensor = torch.tensor(target, dtype=torch.float32).unsqueeze(0)
        
        return seq_tensor, target_tensor


# ==================== 训练函数 ====================

def train(model, train_loader, val_loader, epochs, device):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0.0
        for seq, target in train_loader:
            seq = seq.to(device)      # [batch, seq_len, 1, H, W]
            target = target.to(device) # [batch, 1, H, W]
            
            optimizer.zero_grad()
            output = model(seq)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for seq, target in val_loader:
                seq = seq.to(device)
                target = target.to(device)
                output = model(seq)
                loss = criterion(output, target)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
    
    return train_losses, val_losses


# ==================== 评估函数 ====================

def evaluate(model, test_dataset, device, output_dir):
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    
    ssim_scores = []
    
    with torch.no_grad():
        for idx in range(len(test_dataset)):
            seq, target = test_dataset[idx]
            seq = seq.unsqueeze(0).to(device)  # [1, seq_len, 1, H, W]
            
            # 预测
            pred = model(seq).cpu().squeeze().numpy()
            target_np = target.squeeze().numpy()
            
            # SSIM
            score = ssim(target_np, pred, data_range=1.0)
            ssim_scores.append(score)
            
            # 保存对比图
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(target_np, cmap='gray', vmin=0, vmax=1)
            axes[0].set_title('Ground Truth')
            axes[0].axis('off')
            
            axes[1].imshow(pred, cmap='gray', vmin=0, vmax=1)
            axes[1].set_title(f'Prediction (SSIM: {score:.4f})')
            axes[1].axis('off')
            
            diff = np.abs(target_np - pred)
            axes[2].imshow(diff, cmap='hot', vmin=0, vmax=0.5)
            axes[2].set_title('Difference')
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'frame_{idx:03d}.png'), dpi=100)
            plt.close()
    
    print(f"平均 SSIM: {np.mean(ssim_scores):.4f}")
    # 绘制SSIM折线图
    plt.figure(figsize=(12, 5))
    plt.plot(range(len(ssim_scores)), ssim_scores, marker='o', linewidth=2, markersize=5)
    plt.axhline(y=np.mean(ssim_scores), color='red', linestyle='--', linewidth=2, 
                label=f'Mean SSIM: {np.mean(ssim_scores):.4f}')
    plt.xlabel('Frame Index', fontsize=12)
    plt.ylabel('SSIM Score', fontsize=12)
    plt.title('SSIM Score per Frame', fontsize=14, fontweight='bold')
    plt.ylim([0, 1])
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ssim_curve.png'), dpi=150)
    plt.close()
    print(f"SSIM折线图已保存: {os.path.join(output_dir, 'ssim_curve.png')}")
    
    return ssim_scores


# ==================== 主函数 ====================

def main():
    # 参数
    data_dir = "output_cov/ssim_2/daily/tx"          # 主序列(tx)
    cov_dir  = os.path.join(os.path.dirname(data_dir), "tx_cov")  # 协变量序列(tx_cov)
    output_dir = "output_cov/tx_prediction_ssim_2"
    os.makedirs(output_dir, exist_ok=True)

    seq_len = 10
    batch_size = 8
    epochs = 100
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # 收集并对齐帧
    main_paths = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    cov_paths  = sorted(glob.glob(os.path.join(cov_dir, "*.png")))
    cov_map = {os.path.splitext(os.path.basename(p))[0]: p for p in cov_paths}

    print(f"Found {len(main_paths)} tx frames, {len(cov_paths)} tx_cov frames")

    # 划分
    split_idx = int(0.8 * len(main_paths))
    train_main = main_paths[:split_idx]
    test_main  = main_paths[split_idx - seq_len:]  # 保证测试序列起点可取到

    # 数据集/加载器（输入为双通道：tx + tx_cov）
    to_tensor = transforms.ToTensor()
    full_train_dataset = PairedSequenceDataset(train_main, cov_map, seq_len, to_tensor=to_tensor)
    train_size = int(0.9 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_train_dataset, [train_size, val_size])

    test_dataset = PairedSequenceDataset(test_main, cov_map, seq_len, to_tensor=to_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    # 模型：将输入通道改为2（tx为第1通道，tx_cov为第2通道）
    model = SimpleConvLSTMPredictor(input_channels=2, hidden_dim=64, num_layers=1).to(device)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练/验证
    print("\n开始训练...")
    train_losses, val_losses = train(model, train_loader, val_loader, epochs, device)
    torch.save(model.state_dict(), os.path.join(output_dir, 'model_tx_with_cov.pth'))
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'loss.png'))
    plt.close()
    
    # 评估
    print("\n评估测试集...")
    ssim_scores = evaluate(model, test_dataset, device, os.path.join(output_dir, 'predictions'))
    
    print(f"\n完成！结果保存在: {output_dir}")


if __name__ == "__main__":
    main()