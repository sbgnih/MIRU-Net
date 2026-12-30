import torch
import torch.nn.functional as F
import scipy.io as sio
from scipy import ndimage
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
from NRSLIM_NET_san import NRSLIM_NET, DEVICE
from NRSLIM_UNet import NRSLIM_UNet
from miru_flops import count_iteration_flops
import time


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


plt.rcParams['font.size'] = 14
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def compute_ssim(pred, target, window_size=11, sigma=1.5):
    pred = pred.unsqueeze(0).unsqueeze(0).to(DEVICE)
    target = target.unsqueeze(0).unsqueeze(0).to(DEVICE)
    gauss = torch.exp(-(torch.arange(window_size, device=DEVICE) - window_size // 2) ** 2 / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    window = gauss[:, None] @ gauss[None, :]
    window = window.unsqueeze(0).unsqueeze(0)
    mu1 = F.conv2d(pred, window, padding=window_size // 2)
    mu2 = F.conv2d(target, window, padding=window_size // 2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = F.conv2d(pred ** 2, window, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.conv2d(target ** 2, window, padding=window_size // 2) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size // 2) - mu1_mu2
    C1 = (0.01 * torch.max(target)) ** 2
    C2 = (0.03 * torch.max(target)) ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()


def compute_psnr(pred, target):
    """
    有参考PSNR (Peak Signal-to-Noise Ratio)
    pred, target: [H, W] torch.Tensor 或 numpy array（归一化到0~1）
    """
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred).float()
        target = torch.from_numpy(target).float()
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return 100.0
    return float(20 * torch.log10(1.0 / torch.sqrt(mse)))


def compute_epi(pred, target, percentile=80):
    """
    边缘保持指数 (Edge Preservation Index, EPI)
    基于梯度相关性的有界形式，值域[0,1]，越接近1越优
    EPI = 2 * sum(g_pred * g_target) / (sum(g_pred^2) + sum(g_target^2))
    参考: SSIM结构项的思路，自然有界，不受边缘增强影响
    pred, target: [H, W] torch.Tensor 或 numpy array（归一化到0~1）
    """
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred).float()
        target = torch.from_numpy(target).float()
    if pred.device != target.device:
        target = target.to(pred.device)

    # 水平/垂直梯度
    grad_pred_x = torch.abs(pred[:, 1:] - pred[:, :-1])
    grad_pred_y = torch.abs(pred[1:, :] - pred[:-1, :])
    grad_target_x = torch.abs(target[:, 1:] - target[:, :-1])
    grad_target_y = torch.abs(target[1:, :] - target[:-1, :])

    # 参考图像的梯度幅值（用于确定边缘区域，取前20%）
    grad_mag = torch.sqrt(grad_target_x[:-1, :]**2 + grad_target_y[:, :-1]**2)
    thr = torch.quantile(grad_mag.flatten(), percentile / 100.0)
    edge_mask = grad_mag > thr

    if edge_mask.sum() < 5:
        return 1.0  # 几乎无边缘

    # 对齐到edge_mask尺寸
    gp_x = grad_pred_x[:-1, :]
    gp_y = grad_pred_y[:, :-1]
    gt_x = grad_target_x[:-1, :]
    gt_y = grad_target_y[:, :-1]

    # 只在边缘区域计算
    g_pred = torch.sqrt(gp_x[edge_mask]**2 + gp_y[edge_mask]**2)
    g_target = torch.sqrt(gt_x[edge_mask]**2 + gt_y[edge_mask]**2)

    # 相关系数形式：自然有界[0,1]，且对边缘增强不过度惩罚
    numerator = 2.0 * (g_pred * g_target).sum()
    denominator = (g_pred**2).sum() + (g_target**2).sum()

    if denominator < 1e-10:
        return 1.0

    return float((numerator / denominator).clamp(0.0, 1.0))


def compute_nr_psnr(img, block_size=7):
    img_np = np.asarray(img)
    if img_np.ndim == 3:
        img_np = img_np.mean(axis=-1)
    img_np = img_np.astype(np.float64)

    max_val = np.max(img_np)
    if max_val == 0:
        return 0.0

    local_mean = ndimage.uniform_filter(img_np, size=block_size)
    local_var = ndimage.uniform_filter((img_np - local_mean) ** 2, size=block_size)

    noise_var = np.median(local_var)
    if noise_var <= 1e-10:
        noise_var = np.min(local_var[local_var > 1e-10]) if np.any(local_var > 1e-10) else 1e-10

    return 10 * np.log10(max_val ** 2 / noise_var)


def compute_rmse_contrast(img):
    img_np = np.asarray(img)
    if img_np.ndim == 3:
        img_np = img_np.mean(axis=-1)
    img_np = img_np.astype(np.float64)

    max_val = np.max(img_np)
    if max_val == 0:
        return 0.0

    img_norm = img_np / max_val
    return np.std(img_norm)


def compute_image_entropy(img):
    img_np = np.asarray(img)
    if img_np.ndim == 3:
        img_np = img_np.mean(axis=-1)
    img_np = img_np.astype(np.float64)

    max_val = np.max(img_np)
    if max_val == 0:
        return 0.0

    img_norm = img_np / max_val
    img_int = (img_norm * 255).astype(np.uint8)

    hist, _ = np.histogram(img_int.flatten(), bins=256, range=[0, 256])
    hist = hist / hist.sum()
    hist = hist[hist > 0]

    return -np.sum(hist * np.log2(hist))


def compute_tbr(img, target_percentile=80, bg_percentile=50):
    """
    Target-to-Background Ratio (TBR)
    目标区域均值 / 背景区域均值（dB），越高越好
    自动取上分位p_t为"目标"，下分位p_b为"背景"
    """
    img_np = np.asarray(img)
    if img_np.ndim == 3:
        img_np = img_np.mean(axis=-1)
    img_np = img_np.astype(np.float64)

    thr_high = np.quantile(img_np, target_percentile / 100.0)
    thr_low = np.quantile(img_np, bg_percentile / 100.0)

    target_mean = img_np[img_np >= thr_high].mean()
    bg_mean = img_np[img_np < thr_low].mean()

    if bg_mean < 1e-10:
        return 40.0
    return 20 * np.log10(target_mean / bg_mean)


def build_A1_gpu(xy, ZImage1, TR, randomTR, f_used, device=DEVICE):
    N = xy.shape[0]
    M = len(randomTR)
    nf = len(f_used)
    c = 3e8

    px = torch.from_numpy(xy[:, 0]).to(device, dtype=torch.float32).reshape(-1)
    py = torch.from_numpy(xy[:, 1]).to(device, dtype=torch.float32).reshape(-1)

    if torch.is_tensor(ZImage1):
        pz = ZImage1.flatten().to(device, dtype=torch.float32)
    else:
        pz = torch.from_numpy(ZImage1.flatten()).to(device, dtype=torch.float32)

    if torch.is_tensor(randomTR):
        ant_indices = randomTR.detach().cpu().numpy()
    else:
        ant_indices = np.asarray(randomTR)

    ant_x = torch.from_numpy(TR[ant_indices - 1, 0]).to(device, dtype=torch.float32).reshape(-1)
    ant_y = torch.from_numpy(TR[ant_indices - 1, 1]).to(device, dtype=torch.float32).reshape(-1)
    ant_z = torch.from_numpy(TR[ant_indices - 1, 2]).to(device, dtype=torch.float32).reshape(-1)

    pixels = torch.stack([px, py, pz], dim=1)
    antennas = torch.stack([ant_x, ant_y, ant_z], dim=1)
    r = torch.cdist(pixels, antennas)

    r_exp = r.unsqueeze(-1)
    f_exp = f_used.unsqueeze(0).unsqueeze(0)
    exp_val = torch.exp(-4j * torch.pi * f_exp * r_exp / c)

    A1_complex = exp_val.permute(1, 2, 0).reshape(M * nf, N)
    bb = A1_complex[0, 0:82]
    aa = A1_complex[0:28, 0]
    return A1_complex


def save_recon_plot(x_real, init_img, recon_img, recon_img2, save_path, enhanced_img=None):
    x_real_np = torch.abs(x_real) / torch.max(torch.abs(x_real))
    x_real_np = x_real_np.cpu().detach().numpy()
    init_np = init_img.cpu().detach().numpy()
    recon_np = recon_img.cpu().detach().numpy()
    recon_np2 = recon_img2.cpu().detach().numpy()

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    axes[0].imshow(x_real_np, cmap='gray')
    axes[0].set_title('全采样BP图')
    axes[0].axis('off')

    axes[1].imshow(init_np, cmap='gray')
    axes[1].set_title('初值')
    axes[1].axis('off')

    axes[2].imshow(recon_np, cmap='gray')
    axes[2].set_title('第一次NRSLIM图片')
    axes[2].axis('off')

    axes[3].imshow(recon_np2, cmap='gray')
    axes[3].set_title('第二次NRSLIM图片')
    axes[3].axis('off')

    axes[4].imshow(enhanced_img, cmap='gray')
    axes[4].set_title('最终图片')
    axes[4].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_enhanced_images(enhanced_img, ZImage1_flat, X, Y, save_path_2d, save_path_3d):
    enhanced_np = np.asarray(enhanced_img)
    enhanced_norm = enhanced_np / np.max(enhanced_np)

    fig, ax = plt.subplots()
    ax.imshow(enhanced_norm, cmap='gray')
    ax.axis('off')
    plt.savefig(save_path_2d, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    ZImage1_2d = ZImage1_flat.reshape(81, 81)
    facecolors = plt.cm.gray(enhanced_norm)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, ZImage1_2d, facecolors=facecolors, rstride=1, cstride=1, antialiased=True)
    ax.axis('off')
    plt.savefig(save_path_3d, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = {
        'data_path': os.path.join(base_dir, 'data', 'echo_plane.mat'),# lockingpliers
        'model_path': os.path.join(base_dir, 'logs_NRSLIM', 'best_model.pth'),
        'outf': os.path.join(base_dir, 'inference_result'),
        'itra': 2,
        'Inter_N': 1024,
        'Nx': 81,
        'Ny': 81,
        'z0': -0.43,
        'dx': 0.00375,
        'dy': 0.00375,
        'tao': 10.0,
        'q': 0.70,
        'use_unet': True,
        'unet_bilinear': False,
        'unet_channels': 3,
    }
    os.makedirs(parser['outf'], exist_ok=True)

    print("=" * 50)
    print("NRSLIM_UNet 推理测试")
    print("=" * 50)

    print("\n1. 加载数据...")
    mat = load_mat(parser['data_path'])

    Secho1 = mat['Secho1']
    ZImage1 = mat['ZImage1']
    randomNf = np.asarray(mat['randomNf']).flatten()
    randomTR = np.asarray(mat['randomTR']).flatten()
    x1 = np.asarray(mat['x1'])
    x1 = x1 / np.max(np.abs(x1))
    x_real = np.asarray(mat['x_real'])
    x1 = x1.T
    x_real = x_real.T

    # ZImage1 = np.asarray(mat['ZImage1']).reshape(81, 81).T.reshape(-1)

    y_vec = np.asarray(mat['y_vec'])

    print(f"  Secho1.shape: {Secho1.shape}")
    print(f"  ZImage1.shape: {ZImage1.shape}")
    print(f"  randomNf.shape: {randomNf.shape}")
    print(f"  randomTR.shape: {randomTR.shape}")
    print(f"  x1.shape: {x1.shape}")
    print(f"  x_real.shape: {x_real.shape}")
    print(f"  y_vec.shape: {y_vec.shape}")

    print("\n2. 加载天线坐标...")
    mat_tr = load_mat(os.path.join(base_dir, 'data', 'Arrayplanar.mat'))
    TR = mat_tr['TR']
    print(f"  TR.shape: {TR.shape}")

    print("\n3. 构建频率向量...")
    f = np.arange(36e9, 40.0e9 + 20e6, 50e6)

    print(f"  f.shape: {f.shape}")

    print("\n3.5 计算抽样频率...")
    if torch.is_tensor(randomNf):
        freq_indices = randomNf.detach().cpu().numpy()
    else:
        freq_indices = np.asarray(randomNf)
    f_used = torch.from_numpy(f[freq_indices - 1]).to(DEVICE, dtype=torch.float32).reshape(-1)
    print(f"  f_used.shape: {f_used.shape}")

    print("\n4. 构建坐标网格...")
    Nx, Ny = parser['Nx'], parser['Ny']
    xr = np.linspace(-0.15, 0.15, Nx)
    yr = np.linspace(-0.15, 0.15, Ny)
    X, Y = np.meshgrid(xr, yr, indexing='ij')
    Zr = -parser['z0'] * np.ones_like(X)
    xy = np.stack([X.ravel(), Y.ravel(), Zr.ravel()], axis=1)
    print(f"  xy.shape: {xy.shape}")

    print("\n5. 构建观测矩阵A1...")
    A1 = build_A1_gpu(xy, ZImage1, TR, randomTR, f_used, device=DEVICE)
    print(f"  A1.shape: {A1.shape}")

    print("\n6. 准备输入数据...")

    x_real = np.abs(x_real)
    x_real_tensor = torch.from_numpy(x_real.astype(np.float32)).to(DEVICE)
    x1_tensor = torch.from_numpy(x1.astype(np.complex64)).to(DEVICE)
    y_observe = torch.from_numpy(np.asarray(y_vec).astype(np.complex64).reshape(-1, 1)).to(DEVICE)
    # y_observe = y_observe*1.5
    if y_observe.ndim == 1:
        y_observe = y_observe.unsqueeze(-1)

    print(f"  x_real.shape: {x_real_tensor.shape}")
    print(f"  x1.shape: {x1_tensor.shape}")
    print(f"  y_observe.shape: {y_observe.shape}")

    print("\n7. 初始化模型...")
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
        print(f"  组合模型初始化完成（NRSLIM + U-Net），设备：{DEVICE}")
    else:
        model = nrslim_model
        print(f"  NRSLIM 模型初始化完成，设备：{DEVICE}")

    print("\n8. 加载最优模型权重...")
    state_dict = torch.load(parser['model_path'], map_location=DEVICE, weights_only=True)
    keys_to_remove = [k for k in state_dict.keys() if 'f_used' in k]
    for k in keys_to_remove:
        del state_dict[k]
    model.load_state_dict(state_dict, strict=False)
    print(f"Checkpoint parameters: q={nrslim_model.q.item():.8g}, tao={nrslim_model.tao.item():.8g}")
    model.eval()
    print("  模型加载完成（已跳过 f_used 缓冲区，使用当前推理数据的频率抽样）")
    start = time.perf_counter()
    print("\n9. 执行推理...")
    with torch.no_grad():
        result = model(x_real_tensor, A1, init_x=x1_tensor, y_observe=y_observe)
    print("  推理完成")
    end = time.perf_counter()
    print(f"推理运行时间: {end - start:.2f} 秒")
    flops = count_iteration_flops(nrslim_model, model, x_real_tensor, A1,
                                  init_x=x1_tensor, y_observe=y_observe)
    print(f"一次正规方程预计算及全部迭代: {flops:,} FLOPs")
    print("\n10. 计算评估指标...")

    enhanced_img = torch.tensor(result['enhanced_img'], device=DEVICE, dtype=torch.float32)
    x_real_norm = x_real_tensor / torch.max(x_real_tensor)

    mse = F.mse_loss(enhanced_img, x_real_norm).item()
    ssim = compute_ssim(enhanced_img, x_real_norm)
    epi_enhanced = compute_epi(enhanced_img.cpu(), x_real_norm.cpu())
    psnr_enhanced = compute_psnr(enhanced_img, x_real_norm)

    init_img_tensor = torch.tensor(result['init_img'], device=DEVICE, dtype=torch.float32)
    recon_img_tensor = torch.tensor(result['recon_img'], device=DEVICE, dtype=torch.float32)
    enhanced_img_np = result.get('enhanced_img', None)
    mse1 = F.mse_loss(recon_img_tensor, x_real_norm).item()
    ssim1 = compute_ssim(recon_img_tensor, x_real_norm)
    epi1 = compute_epi(recon_img_tensor.cpu(), x_real_norm.cpu())
    psnr1 = compute_psnr(recon_img_tensor, x_real_norm)

    recon_img_tensor2 = torch.tensor(result['recon2_img'], device=DEVICE, dtype=torch.float32)

    mse2 = F.mse_loss(recon_img_tensor2, x_real_norm).item()
    ssim2 = compute_ssim(recon_img_tensor2, x_real_norm)
    epi2 = compute_epi(recon_img_tensor2.cpu(), x_real_norm.cpu())
    psnr2 = compute_psnr(recon_img_tensor2, x_real_norm)
    nr_psnr_recon = compute_nr_psnr(result['recon_img'])
    nr_psnr_recon2 = compute_nr_psnr(result['recon2_img'])
    nr_psnr_enhanced = compute_nr_psnr(result['enhanced_img'])

    rmse_contrast_recon = compute_rmse_contrast(result['recon_img'])
    rmse_contrast_recon2 = compute_rmse_contrast(result['recon2_img'])
    rmse_contrast_enhanced = compute_rmse_contrast(result['enhanced_img'])

    entropy_recon = compute_image_entropy(result['recon_img'])
    entropy_recon2 = compute_image_entropy(result['recon2_img'])
    entropy_enhanced = compute_image_entropy(result['enhanced_img'])

    tbr_recon = compute_tbr(result['recon_img'])
    tbr_recon2 = compute_tbr(result['recon2_img'])
    tbr_enhanced = compute_tbr(result['enhanced_img'])


    print(f"  MSE_enhanced: {mse:.6f}")
    print(f"  SSIM_enhanced: {ssim:.6f}")
    print(f"  PSNR_enhanced: {psnr_enhanced:.2f} dB")
    print(f"  EPI_enhanced: {epi_enhanced:.4f}")
    print(f"  NR-PSNR_enhanced={nr_psnr_enhanced:.2f} dB")
    print(f"  RMSE_Contrast_enhanced: {rmse_contrast_enhanced:.6f}")
    print(f"  Entropy_enhanced: {entropy_enhanced:.6f}")
    print(f"  TBR_enhanced: {tbr_enhanced:.2f} dB")

    # print(f"  无参考PSNR: recon={nr_psnr_recon:.2f} dB, recon2={nr_psnr_recon2:.2f} dB, enhanced={nr_psnr_enhanced:.2f} dB")

    print("\n11. 保存结果...")
    save_path = os.path.join(parser['outf'], 'result_comparison.png')
    save_recon_plot(x_real_tensor, init_img_tensor, recon_img_tensor, recon_img_tensor2, save_path,
                    enhanced_img=enhanced_img_np)
    print(f"  对比图已保存: {save_path}")

    save_path_2d = os.path.join(parser['outf'], 'enhanced_2d.png')
    save_path_3d = os.path.join(parser['outf'], 'enhanced_3d.png')
    save_enhanced_images(enhanced_img_np, ZImage1, X, Y, save_path_2d, save_path_3d)
    print(f"  增强图(2D)已保存: {save_path_2d}")
    print(f"  增强图(3D)已保存: {save_path_3d}")

    def _to_numpy(x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        if isinstance(x, list):
            return np.array(x)
        return np.asarray(x) if x is not None else None

    result_dict = {
        'recon_img': _to_numpy(result['recon_img']),
        'init_img': _to_numpy(result['init_img']),
        'enhanced_img': _to_numpy(result.get('enhanced_img', None)),
        'mse': np.array([mse]),
        'ssim': np.array([ssim]),
        'psnr1': np.array([psnr1]),
        'psnr2': np.array([psnr2]),
        'psnr_enhanced': np.array([psnr_enhanced]),
        'epi1': np.array([epi1]),
        'epi2': np.array([epi2]),
        'epi_enhanced': np.array([epi_enhanced]),
        'ssim_list': _to_numpy(result['ssim_list']),
        'nr_psnr_recon': np.array([nr_psnr_recon]),
        'nr_psnr_recon2': np.array([nr_psnr_recon2]),
        'nr_psnr_enhanced': np.array([nr_psnr_enhanced]),
        'rmse_contrast_recon': np.array([rmse_contrast_recon]),
        'rmse_contrast_recon2': np.array([rmse_contrast_recon2]),
        'rmse_contrast_enhanced': np.array([rmse_contrast_enhanced]),
        'entropy_recon': np.array([entropy_recon]),
        'entropy_recon2': np.array([entropy_recon2]),
        'entropy_enhanced': np.array([entropy_enhanced]),
        'tbr_recon': np.array([tbr_recon]),
        'tbr_recon2': np.array([tbr_recon2]),
        'tbr_enhanced': np.array([tbr_enhanced])
    }
    savemat_path = os.path.join(parser['outf'], 'result.mat')
    try:
        sio.savemat(savemat_path, result_dict)
        print(f"  数值结果已保存: {savemat_path}")
    except Exception as e:
        print(f"  警告：保存 result.mat 失败 ({e})，改为 HDF5 格式...")
        import h5py as _h5
        with _h5.File(savemat_path, 'w') as _f:
            for _k, _v in result_dict.items():
                if _v is None:
                    continue
                _f.create_dataset(_k, data=_v)

    print("\n" + "=" * 50)
    print("推理完成！")
    print("=" * 50)


if __name__ == '__main__':
    main()