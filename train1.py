import torch
import torch.optim as optim
import torch.nn.functional as F
import scipy.io as sio
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from torch.utils.data import Dataset, DataLoader
from NRSLIM_NET_san import NRSLIM_NET, DEVICE
from NRSLIM_UNet import NRSLIM_UNet
import time


def print_gpu_memory(prefix=""):
    """打印当前 GPU 显存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(DEVICE) / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(DEVICE) / (1024 ** 2)
        max_allocated = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        max_reserved = torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2)

        print(f"{prefix}GPU Memory - Allocated: {allocated:.2f} MB, Reserved: {reserved:.2f} MB")
        print(f"{prefix}                 Max Allocated: {max_allocated:.2f} MB, Max Reserved: {max_reserved:.2f} MB")
    else:
        print(f"{prefix}CUDA is not available")

def load_mat(path):
    """加载 .mat 文件，自动兼容 v5 与 v7.3 (HDF5) 格式"""
    try:
        return sio.loadmat(path)
    except NotImplementedError:
        pass

    result = {}
    with h5py.File(path, 'r') as f:
        for key in f.keys():
            if key.startswith('#'):
                continue
            val = f[key]
            if val.dtype.names and 'real' in val.dtype.names:
                real = val['real'][:]
                imag = val['imag'][:]
                result[key] = real + 1j * imag
            else:
                result[key] = val[:]
    return result

# 绘图风格设置
plt.rcParams['font.size'] = 14
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def compute_ssim(pred, target, window_size=11, sigma=1.5):
    """计算 SSIM 指标"""
    pred = pred.unsqueeze(0).unsqueeze(0)
    target = target.unsqueeze(0).unsqueeze(0)
    gauss = torch.exp(-(torch.arange(window_size, device=DEVICE) - window_size//2)**2 / (2*sigma**2))
    gauss = gauss / gauss.sum()
    window = gauss[:, None] @ gauss[None, :]
    window = window.unsqueeze(0).unsqueeze(0)
    mu1 = F.conv2d(pred, window, padding=window_size//2)
    mu2 = F.conv2d(target, window, padding=window_size//2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    sigma1_sq = F.conv2d(pred**2, window, padding=window_size//2) - mu1_sq
    sigma2_sq = F.conv2d(target**2, window, padding=window_size//2) - mu2_sq
    sigma12 = F.conv2d(pred*target, window, padding=window_size//2) - mu1_mu2
    C1 = (0.01 * torch.max(target))**2
    C2 = (0.03 * torch.max(target))**2
    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq+mu2_sq+C1)*(sigma1_sq+sigma2_sq+C2))
    return ssim_map.mean()

def edge_loss(pred, target):
    """
    梯度域边缘保留损失：约束重建图像与真实图像的梯度分布一致
    有助于保留弱目标的边缘，防止U-Net过度平滑导致弱目标消失

    pred, target: [Nx, Ny] 归一化到0~1的灰度图像
    返回: scalar loss
    """
    # 水平方向梯度 (行差分)
    grad_pred_x = torch.abs(pred[1:, :] - pred[:-1, :])
    grad_target_x = torch.abs(target[1:, :] - target[:-1, :])

    # 垂直方向梯度 (列差分)
    grad_pred_y = torch.abs(pred[:, 1:] - pred[:, :-1])
    grad_target_y = torch.abs(target[:, 1:] - target[:, :-1])

    # L1损失（对异常值更鲁棒）
    loss_x = F.l1_loss(grad_pred_x, grad_target_x)
    loss_y = F.l1_loss(grad_pred_y, grad_target_y)

    return loss_x + loss_y

# ====================== 参数设置 ======================
parser = {
    'data_root': './data',
    'outf': './logs_NRSLIM',
    'itra': 2,
    'Inter_N': 1024,
    'Nx': 81,
    'Ny': 81,
    'z0': -0.45,
    'dx': 0.00375,
    'dy': 0.00375,
    'tao': 10.0,
    'q': 0.7,
    'lr_q': 1e-2,
    'lr_tao': 1e-2,
    'lr_unet': 1e-3,           # U-Net 学习率
    'num_epoch': 4,
    'is_train': True,
    'batch_size': 5,
    'seed': 42,
    'use_unet': True,           # 是否使用 U-Net
    'unet_bilinear': False,     # U-Net 是否使用双线性上采样
    'unet_channels': 3,         # U-Net 输入通道数（原始图像 + aa权重 + 边缘权重）
}
os.makedirs(parser['outf'], exist_ok=True)
torch.manual_seed(parser['seed'])

# ====================== 数据集定义 ======================
class NRSLIM_Dataset(Dataset):
    def __init__(self, data_dir, Nx=81, Ny=81, device=DEVICE):
        self.data_dir = data_dir
        self.Nx = Nx
        self.Ny = Ny
        self.device = device
        self.file_list = sorted(glob.glob(os.path.join(data_dir, 'echo_*.mat')))
        if len(self.file_list) == 0:
            raise RuntimeError(f"在 {data_dir} 中未找到任何 echo_*.mat 文件")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        mat = load_mat(self.file_list[idx])

        x_real = np.asarray(mat['x_real']).astype(np.complex64).reshape(self.Nx, self.Ny)
        x_real = abs(x_real)
        x_real = torch.from_numpy(x_real).to(self.device, dtype=torch.float32)

        y = np.asarray(mat['y_vec']).astype(np.complex64).reshape(-1, 1)
        x1 = np.asarray(mat['x1']).astype(np.complex64).reshape(self.Nx, self.Ny)

        y = torch.from_numpy(y).to(self.device, dtype=torch.complex64)
        x1 = torch.from_numpy(x1).to(self.device, dtype=torch.complex64)
        x1 = x1.T
        x_real = x_real.T
        # 假设 ZImage1 当前是形状 [6561] 的 Tensor
        ZImage1_processed = np.asarray(mat['ZImage1']).reshape(81, 81).T.reshape(-1)
        ZImage1 = torch.from_numpy(ZImage1_processed).to(self.device, dtype=torch.float32)
        # ZImage1 = torch.from_numpy(np.asarray(mat['ZImage1']).reshape(-1)).to(self.device, dtype=torch.float32)
        randomTR = torch.from_numpy(np.asarray(mat['randomTR_col']).reshape(-1)).to(self.device, dtype=torch.int64)
        randomNf = torch.from_numpy(np.asarray(mat['randomNf_col']).reshape(-1)).to(self.device, dtype=torch.int64)
        return x_real, y, x1, ZImage1, randomTR, randomNf

# ====================== 辅助函数：绘制图像 ======================
def save_recon_plot(x_real, init_img, recon_img, save_path, title_prefix="", enhanced_img=None):
    """绘制真实图像、初始图像、重建图像对比图，可包含增强图像"""
    x_real_np = torch.abs(x_real) / torch.max(torch.abs(x_real))
    x_real_np = x_real_np.cpu().detach().numpy()
    init_np = init_img.cpu().detach().numpy()
    recon_np = recon_img.cpu().detach().numpy()

    if enhanced_img is not None:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[3].imshow(enhanced_img, cmap='gray')
        axes[3].set_title('U-Net增强')
        axes[3].axis('off')
    else:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(x_real_np, cmap='gray')
    axes[0].set_title('真实图像')
    axes[0].axis('off')
    axes[1].imshow(init_np, cmap='gray')
    axes[1].set_title('初始RMA重构')
    axes[1].axis('off')
    axes[2].imshow(recon_np, cmap='gray')
    axes[2].set_title('NRSLIM重建')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def build_A1_gpu(xy, ZImage1, TR, randomTR, f_used, device=DEVICE):
    """
    xy: (N, 2) 或 (N, 3) 像素平面坐标 (x,y)
    ZImage1: (Nx, Ny) 或 (N,) 深度
    TR: (num_antennas, 3)
    randomTR: (M,) 天线索引 (1-indexed 或 0-indexed)
    f_used: (nf,) 已抽样的频率值（直接传入，不再在函数内部计算）
    """
    N = xy.shape[0]
    M = len(randomTR)
    nf = len(f_used)
    c = 3e8
    px = torch.from_numpy(xy[:, 0]).to(device, dtype=torch.float32).reshape(-1)
    py = torch.from_numpy(xy[:, 1]).to(device, dtype=torch.float32).reshape(-1)
    pz = ZImage1.flatten().to(device, dtype=torch.float32)

    if torch.is_tensor(randomTR):
        ant_indices = randomTR.detach().cpu().numpy()
    else:
        ant_indices = np.asarray(randomTR)

    ant_x = torch.from_numpy(TR[ant_indices-1, 0]).to(device, dtype=torch.float32).reshape(-1)
    ant_y = torch.from_numpy(TR[ant_indices-1, 1]).to(device, dtype=torch.float32).reshape(-1)
    ant_z = torch.from_numpy(TR[ant_indices-1, 2]).to(device, dtype=torch.float32).reshape(-1)

    pixels = torch.stack([px, py, pz], dim=1)
    antennas = torch.stack([ant_x, ant_y, ant_z], dim=1)
    r = torch.cdist(pixels, antennas)

    r_exp = r.unsqueeze(-1)
    f_exp = f_used.unsqueeze(0).unsqueeze(0)
    exp_val = torch.exp(-4j * torch.pi * f_exp * r_exp / c)

    A1_complex = exp_val.permute(1, 2, 0).reshape(M * nf, N)
    return A1_complex

# ====================== 主函数 ======================
def main():
    f = np.arange(36e9, 40.0e9 + 10e6, 50e6)

    mat1 = sio.loadmat(os.path.join(parser['data_root'], 'Arrayplanar.mat'))
    TR = mat1['TR']
    train_dir = os.path.join(parser['data_root'], 'train')
    val_dir   = os.path.join(parser['data_root'], 'valide')

    train_dataset = NRSLIM_Dataset(train_dir, parser['Nx'], parser['Ny'], DEVICE)
    val_dataset   = NRSLIM_Dataset(val_dir,   parser['Nx'], parser['Ny'], DEVICE)

    print(f"训练集样本数：{len(train_dataset)}")
    print(f"验证集样本数：{len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=parser['batch_size'], shuffle=False)
    val_loader_batch = DataLoader(val_dataset, batch_size=5, shuffle=False)

    _, _, _, _, _, randomNf_first = train_dataset[0]
    if torch.is_tensor(randomNf_first):
        freq_indices = randomNf_first.detach().cpu().numpy()
    else:
        freq_indices = np.asarray(randomNf_first)
    f_used = torch.from_numpy(f[freq_indices-1]).to(DEVICE, dtype=torch.float32).reshape(-1)
    print(f"频率抽样完成，f_used.shape: {f_used.shape}")

    nrslim_model = NRSLIM_NET(
        Nx=parser['Nx'], Ny=parser['Ny'],
        Inter_N=parser['Inter_N'],
        z0=parser['z0'], dx=parser['dx'], dy=parser['dy'],
        itra=parser['itra'], tao=parser['tao'], q=parser['q'],
        f_used=f_used,
        device=DEVICE
    ).to(DEVICE)

    if parser['use_unet']:
        model = NRSLIM_UNet(
            nrslim_model,
            unet_channels=parser['unet_channels'],
            unet_bilinear=parser['unet_bilinear']
        ).to(DEVICE)
        print(f"组合模型初始化完成（NRSLIM + U-Net），设备：{DEVICE}")
    else:
        model = nrslim_model
        print(f"NRSLIM 网络初始化完成，设备：{DEVICE}")

    print(f"初始可学习参数：q={model.nrslim.q.item():.4f}, "
          f"threshold={model.nrslim.threshold.item():.4f}, tao={model.nrslim.tao.item():.4f}")
    print_gpu_memory("【模型初始化后】")

    if parser['use_unet']:
        # 构建优化器参数列表
        optim_params = [
            {'params': [model.nrslim.q_raw], 'lr': parser['lr_q']},
            {'params': [model.nrslim.threshold_raw], 'lr': parser['lr_q']},
            {'params': [model.nrslim.tao_raw], 'lr': parser['lr_tao']},
            {'params': model.unet.parameters(), 'lr': parser['lr_unet']}
        ]
        # 如果使用可学习gate版本，加入gate_min_raw和gate_max_raw
        if hasattr(model.nrslim, 'gate_min_raw') and hasattr(model.nrslim, 'gate_max_raw'):
            optim_params.append({'params': [model.nrslim.gate_min_raw], 'lr': parser['lr_q'] * 0.5})
            optim_params.append({'params': [model.nrslim.gate_max_raw], 'lr': parser['lr_q'] * 0.5})
            print("  [检测到可学习Gate参数] gate_min_raw/gate_max_raw已加入优化器")
        optimizer = optim.Adam(optim_params)
    else:
        optimizer = optim.Adam([
            {'params': [model.q_raw], 'lr': parser['lr_q']},
            {'params': [model.threshold_raw], 'lr': parser['lr_q']},
            {'params': [model.tao_raw], 'lr': parser['lr_tao']}
        ])
    Nx = 81
    Ny = 81
    z0 = -0.45
    xr = np.linspace(-0.15, 0.15, Nx)
    yr = np.linspace(-0.15, 0.15, Ny)

    X, Y = np.meshgrid(xr, yr, indexing='ij')
    Zr = -z0 * np.ones_like(X)

    xy = np.stack([X.ravel(), Y.ravel(), Zr.ravel()], axis=1)
    if parser['is_train']:
        train_loss_history = []
        val_loss_history = []
        q_grad_history = []
        tao_grad_history = []
        best_val_loss = float('inf')

        for epoch in range(parser['num_epoch']):
            Tpause = 0
            model.train()
            epoch_loss = 0.0
            num_samples = 0
            start = time.perf_counter()
            train_mse, train_psnr, train_ssim = 0.0, 0.0, 0.0
            for batch_idx, (x_real_batch, y_batch, x1_batch, ZImage1_batch, randomTR_batch, _) in enumerate(train_loader):

                batch_size = x_real_batch.size(0)
                optimizer.zero_grad()
                batch_loss = 0.0

                if parser['use_unet']:
                    nrslim_model = model.nrslim
                else:
                    nrslim_model = model

                for i in range(batch_size):
                    ZImage1 = ZImage1_batch[i]
                    randomTR = randomTR_batch[i]
                    A1 = build_A1_gpu(xy, ZImage1, TR, randomTR, f_used, device=DEVICE)
                    x_real = x_real_batch[i]
                    y = y_batch[i]
                    x1 = x1_batch[i]

                    res = model(x_real, A1=A1, init_x=x1, y_observe=y)
                    if parser['use_unet']:
                        yita = res['yita']
                        residual = res['residual']
                        X_SILM = res['X_SILM']
                        M_obs = res['M_obs']
                        N = res['N']
                        q = res['q']
                        tao = res['tao']
                        loss1 = res['loss1']

                        x_real_norm = torch.abs(x_real) / torch.max(torch.abs(x_real))
                        enhanced_tensor = res['enhanced_tensor'].squeeze(0)
                        mse_loss = F.mse_loss(enhanced_tensor, x_real_norm)
                        ssim_loss = compute_ssim(enhanced_tensor, x_real_norm)

                        edge_loss_val = edge_loss(enhanced_tensor, x_real_norm)
                        loss = 1.0*loss1 +1.0*(0.95* mse_loss + 0.05 * (1 - ssim_loss))
                    else:
                        loss = res['loss1']

                    scaled_loss = loss / batch_size
                    scaled_loss.backward()
                    batch_loss += loss.item()

                    train_mse += mse_loss
                    train_psnr += res['psnr_list'][-1]
                    train_ssim += ssim_loss
                    print(f" MSE={mse_loss:.6f},  SSIM={ssim_loss:.4f},  EdgeLoss={edge_loss_val:.6f}")

                optimizer.step()
                epoch_loss += batch_loss
                num_samples += batch_size

                if (batch_idx + 1) % 1 == 0:
                    print(f"Epoch [{epoch+1}/{parser['num_epoch']}] Batch {batch_idx+1}/{len(train_loader)} Loss: {batch_loss/batch_size:.6f}")
                    print(f"  q_base={nrslim_model.q.item():.4f}, "
                          f"threshold={nrslim_model.threshold.item():.4f}, q_eff_value={res['q_eff_value']:.4f},"
                          f"tao={nrslim_model.tao.item():.4f}")
                    print_gpu_memory("  [Batch结束]")
                    Tpause = Tpause + 1

            avg_loss = epoch_loss / num_samples
            train_loss_history.append(avg_loss)
            end = time.perf_counter()
            print(f"100条训练运行时间: {end - start:.2f} 秒")
            print_gpu_memory("【训练阶段结束】")
            print("暂停20s散热")
            time.sleep(20)
            if nrslim_model.q_raw.grad is not None:
                q_grad_history.append(nrslim_model.q_raw.grad.abs().item())
            else:
                q_grad_history.append(0.0)
            if nrslim_model.tao_raw.grad is not None:
                tao_grad_history.append(nrslim_model.tao_raw.grad.abs().item())
            else:
                tao_grad_history.append(0.0)

            train_mse /= len(train_dataset)
            train_psnr /= len(train_dataset)
            train_ssim /= len(train_dataset)

            val_mse, val_psnr, val_ssim, val_loss = 0.0, 0.0, 0.0, 0.0
            with torch.no_grad():
                for batch_idx, (x_real_batch, y_batch, x1_batch, ZImage1_batch, randomTR_batch, _) in enumerate(val_loader_batch):

                    batch_size = x_real_batch.size(0)
                    for i in range(batch_size):
                        ZImage1 = ZImage1_batch[i]
                        randomTR = randomTR_batch[i]
                        A1 = build_A1_gpu(xy, ZImage1, TR, randomTR, f_used, device=DEVICE)
                        res = model(x_real_batch[i], A1,
                                    init_x=x1_batch[i], y_observe=y_batch[i])
                        val_enhanced_tensor = res['enhanced_tensor'].squeeze(0)
                        val_mse_loss = F.mse_loss(val_enhanced_tensor, x_real_batch[i])
                        val_ssim_loss = compute_ssim(val_enhanced_tensor, x_real_batch[i])
                        val_edge_loss_val = edge_loss(val_enhanced_tensor, x_real_batch[i])
                        lossv = res['loss1']
                        val_loss += (1.0*lossv +1.0*(0.95* val_mse_loss + 0.05 * (1 - val_ssim_loss))).item()
                        val_mse += val_mse_loss
                        val_psnr += res['psnr_list'][-1]
                        val_ssim += val_ssim_loss
                        if batch_idx == len(val_loader_batch) - 1 and i == batch_size - 1:
                            last_res = res
                            last_x_real = x_real_batch[i]
                            print(f"\n  === 最后验证样本 ===")
                            print(f"  MSE: {val_mse_loss:.6f}")
                            print(f"  SSIM: {val_ssim_loss:.6f}")

            num_val_samples = len(val_dataset)
            avg_val_loss = val_loss / num_val_samples
            val_mse /= num_val_samples
            val_psnr /= num_val_samples
            val_ssim /= num_val_samples
            print(f"\nEpoch [{epoch+1}/{parser['num_epoch']}]")
            print(f"  Train: Loss={avg_loss:.6f}, MSE={train_mse:.6f},  SSIM={train_ssim:.4f}")
            print(f"  Val:   Loss={avg_val_loss:.6f}, MSE={val_mse:.6f},  SSIM={val_ssim:.4f}")
            print(f"  q_base={nrslim_model.q.item():.4f}, "
                  f"threshold={nrslim_model.threshold.item():.4f}, tao={nrslim_model.tao.item():.4f}")
            print(f"  Gradients: q_grad={q_grad_history[-1]:.6e}, tao_grad={tao_grad_history[-1]:.6e}")
            print_gpu_memory("【验证阶段结束】")
            end1 = time.perf_counter()
            print(f"val1运行时间: {end1 - end:.2f} 秒")
            if last_res is not None:
                init_img_tensor = torch.tensor(last_res['init_img'], device=DEVICE, dtype=torch.float32)
                recon_img_tensor = torch.tensor(last_res['recon_img'], device=DEVICE, dtype=torch.float32)
                enhanced_img_np = None
                if parser['use_unet'] and 'enhanced_img' in last_res:
                    enhanced_img_np = last_res['enhanced_img']
                save_path = os.path.join(parser['outf'], f'recon_epoch_{epoch + 1:03d}.png')
                save_recon_plot(last_x_real, init_img_tensor, recon_img_tensor, save_path, enhanced_img=enhanced_img_np)
                print(f"  保存重建图像对比：{save_path}")
            end2 = time.perf_counter()
            print(f"val运行时间: {end2 - end1:.2f} 秒")
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), os.path.join(parser['outf'], 'best_model.pth'))
                print(f"  保存最佳模型，Val Loss: {best_val_loss:.6f}")

            torch.save(model.state_dict(), os.path.join(parser['outf'], f'model_epoch_{epoch + 1:03d}.pth'))
            print(f"  保存第 {epoch + 1} 轮模型参数")
            end = time.perf_counter()
            print(f"一轮运行时间: {end - start:.2f} 秒")

        plt.figure()
        plt.plot(range(1, parser['num_epoch']+1), q_grad_history, label='q gradient', marker='o')
        plt.plot(range(1, parser['num_epoch']+1), tao_grad_history, label='tao gradient', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('Average |Gradient|')
        plt.legend()
        plt.grid(True)
        plt.title('Gradient Curves')
        plt.savefig(os.path.join(parser['outf'], 'gradient_curves.png'))
        plt.close()

        plt.figure()
        plt.plot(range(1, parser['num_epoch']+1), train_loss_history, label='Train Loss')

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.title('Loss Curves')
        plt.savefig(os.path.join(parser['outf'], 'loss_curve.png'))
        plt.close()

        torch.save(model.state_dict(), os.path.join(parser['outf'], 'final_model.pth'))
        print(f"模型和曲线已保存至：{parser['outf']}")

if __name__ == '__main__':
    main()
