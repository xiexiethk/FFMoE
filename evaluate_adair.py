"""
AdaIR 测试评估脚本
评估指标: PSNR, SSIM, LPIPS, MAE, FSIM
支持可视化保存推理结果
"""

import os
import torch
import argparse
import numpy as np
from PIL import Image
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

# 导入当前项目模型
from net.model_hfemoe import AdaIR


def forward_x4(model, x):
    preds = []
    for dims in (None, (-1,), (-2,), (-2, -1)):
        aug = x if dims is None else torch.flip(x, dims=dims)
        pred = model(aug)
        preds.append(pred if dims is None else torch.flip(pred, dims=dims))
    return torch.stack(preds, dim=0).mean(dim=0)


def extract_model_state_dict(checkpoint):
    if 'state_dict' not in checkpoint:
        return checkpoint

    state_dict = checkpoint['state_dict']
    ema_prefix = 'net_ema.module.'
    net_prefix = 'net.'

    ema_state_dict = {
        k[len(ema_prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(ema_prefix)
    }
    if ema_state_dict:
        return ema_state_dict

    net_state_dict = {
        k[len(net_prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(net_prefix)
    }
    if net_state_dict:
        return net_state_dict

    return state_dict


def infer_model_kwargs(state_dict):
    has_crack_prior = any(k.startswith('crack_prior.') for k in state_dict.keys())
    has_expert_adapter = any('.adapter.' in k for k in state_dict.keys())
    return {
        'use_crack_prior': has_crack_prior,
        'use_expert_adapter': has_expert_adapter,
    }

# ============ MAE ============
def compute_mae(img1, img2):
    """计算MAE (Mean Absolute Error)"""
    if isinstance(img1, np.ndarray):
        img1 = torch.from_numpy(img1)
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2)
    return torch.mean(torch.abs(img1 - img2)).item()


# ============ FSIM ============
def compute_fsim(img1, img2):
    """计算FSIM (Feature Similarity Index) 基于相位一致性"""
    # 转为numpy
    if torch.is_tensor(img1):
        img1 = img1.cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.cpu().numpy()

    # 如果是3通道，取均值转为灰度
    if img1.ndim == 3:
        img1 = np.mean(img1, axis=0)
    if img2.ndim == 3:
        img2 = np.mean(img2, axis=0)

    # 计算梯度
    def gradient(img):
        gx = convolve2d(img, [[-1, 0, 1]], mode='same', boundary='symm')
        gy = convolve2d(img, [[-1], [0], [1]], mode='same', boundary='symm')
        return gx, gy

    img1_gx, img1_gy = gradient(img1)
    img2_gx, img2_gy = gradient(img2)

    # 梯度幅值
    mag1 = np.sqrt(img1_gx**2 + img1_gy**2 + 1e-8)
    mag2 = np.sqrt(img2_gx**2 + img2_gy**2 + 1e-8)

    # 梯度方向相似性
    def gradient_similarity(gx1, gy1, gx2, gy2):
        dot = gx1 * gx2 + gy1 * gy2
        mag_product = np.sqrt(gx1**2 + gy1**2 + 1e-8) * np.sqrt(gx2**2 + gy2**2 + 1e-8)
        return np.abs(dot) / (mag_product + 1e-8)

    gs = gradient_similarity(img1_gx, img1_gy, img2_gx, img2_gy)

    # FSIM
    pc1 = mag1 / (np.max(mag1) + 1e-8)
    pc2 = mag2 / (np.max(mag2) + 1e-8)
    fsim = gs * (2 * pc1 * pc2 + 1e-8) / (pc1**2 + pc2**2 + 1e-8)

    return np.mean(fsim)


# ============ Dataset ============
class TestDataset(torch.utils.data.Dataset):
    """壁画测试数据集"""
    def __init__(self, lq_dir, gt_dir):
        self.lq_dir = lq_dir
        self.gt_dir = gt_dir
        self.names = sorted(os.listdir(lq_dir))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        lq_path = os.path.join(self.lq_dir, name)
        gt_path = os.path.join(self.gt_dir, name)

        lq = Image.open(lq_path).convert('RGB')
        gt = Image.open(gt_path).convert('RGB')

        lq = torch.from_numpy(np.array(lq)).float().permute(2, 0, 1) / 255.0
        gt = torch.from_numpy(np.array(gt)).float().permute(2, 0, 1) / 255.0

        return lq, gt, name


# ============ 可视化 ============
def visualize_results(lq, restored, gt, save_path):
    """保存可视化对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 转为numpy并调整维度
    if lq.ndim == 3 and lq.shape[0] == 3:
        lq_np = lq.transpose(1, 2, 0)
        rest_np = restored.transpose(1, 2, 0)
        gt_np = gt.transpose(1, 2, 0)
    else:
        lq_np = lq
        rest_np = restored
        gt_np = gt

    # 裁剪到[0,1]范围
    lq_np = np.clip(lq_np, 0, 1)
    rest_np = np.clip(rest_np, 0, 1)
    gt_np = np.clip(gt_np, 0, 1)

    axes[0].imshow(lq_np)
    axes[0].set_title('Degraded (Input)', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(rest_np)
    axes[1].set_title('Restored (Output)', fontsize=12)
    axes[1].axis('off')

    axes[2].imshow(gt_np)
    axes[2].set_title('Ground Truth', fontsize=12)
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def compute_psnr(img1, img2):
    """计算PSNR"""
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)


def compute_ssim(img1, img2):
    """计算SSIM"""
    from skimage.metrics import structural_similarity
    # img1, img2 are in (C, H, W) format
    img1 = img1.transpose(1, 2, 0)
    img2 = img2.transpose(1, 2, 0)
    # Dynamic win_size based on image size
    min_dim = min(img1.shape[0], img1.shape[1])
    # Ensure win_size is odd and <= min_dim
    if min_dim < 3:
        return 1.0  # Very small image
    win_size = min_dim if min_dim % 2 == 1 else min_dim - 1
    if win_size > 7:
        win_size = 7
    if win_size > min_dim:
        win_size = min_dim if min_dim % 2 == 1 else min_dim - 1
    return structural_similarity(img1, img2, data_range=1, channel_axis=2, win_size=win_size)


def main():
    parser = argparse.ArgumentParser(description='AdaIR 测试评估')
    parser.add_argument('--model_path', type=str,
                        default='/data/sbb/Projects/BIHUA/adair_innov/AdaIR/epoch=149-step=32400.ckpt',
                        help='Path to the trained model')
    parser.add_argument('--degraded_dir', type=str,
                        default='/data/sbb/Projects/BIHUA/dataset_split/degraded/test',
                        help='Degraded images directory')
    parser.add_argument('--original_dir', type=str,
                        default='/data/sbb/Projects/BIHUA/dataset_split/orignal/test',
                        help='Original (GT) images directory')
    parser.add_argument('--output', type=str,
                        default='/data/sbb/Projects/BIHUA/adair_innov/test_results_bihua',
                        help='Output folder for restored images')
    parser.add_argument('--vis', type=str,
                        default='/data/sbb/Projects/BIHUA/adair_innov/visualization_bihua',
                        help='Output folder for visualization')
    parser.add_argument('--gpu', type=int, default=3,
                        help='GPU编号')
    args = parser.parse_args()

    # 设置GPU
    visible_gpu = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if visible_gpu is not None:
        device = torch.device('cuda:0')
    else:
        device = torch.device(f'cuda:{args.gpu}')

    print(f"\n使用GPU: {args.gpu} (实际设备: {device})")
    print(f"模型权重: {args.model_path}")
    print(f"退化图片: {args.degraded_dir}")
    print(f"原始图片: {args.original_dir}")

    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.vis, exist_ok=True)

    # 加载模型
    print("\n加载模型...")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    state_dict = extract_model_state_dict(checkpoint)
    model_kwargs = infer_model_kwargs(state_dict)
    print(f"模型配置: use_crack_prior={model_kwargs['use_crack_prior']}, use_expert_adapter={model_kwargs['use_expert_adapter']}")

    net = AdaIR(decoder=True, **model_kwargs)
    net.load_state_dict(state_dict)

    net = net.to(device)
    net.eval()

    # 初始化LPIPS
    import lpips
    lpips_model = lpips.LPIPS(net='alex').to(device)

    # 加载数据
    print("加载数据集...")
    dataset = TestDataset(args.degraded_dir, args.original_dir)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    print(f"\n{'=' * 60}")
    print(f"开始测试评估，共 {len(dataset)} 张图片")
    print(f"{'=' * 60}\n")

    psnr_list = []
    ssim_list = []
    lpips_list = []
    mae_list = []
    fsim_list = []

    pbar = tqdm(dataloader, desc="Testing")
    for idx, (img, label, name) in enumerate(pbar):
        img = img.to(device)
        label = label.to(device)

        # 推理
        with torch.no_grad():
            pred = forward_x4(net, img)

        # 转为numpy
        pred_np = pred.squeeze(0).cpu().numpy()
        label_np = label.squeeze(0).cpu().numpy()
        img_np = img.squeeze(0).cpu().numpy()

        # 计算指标
        temp_psnr = compute_psnr(pred_np, label_np)
        temp_ssim = compute_ssim(pred_np, label_np)

        # LPIPS
        temp_lpips = lpips_model(pred, label).item()

        # MAE
        temp_mae = compute_mae(pred, label)

        # FSIM
        temp_fsim = compute_fsim(pred_np, label_np)

        psnr_list.append(temp_psnr)
        ssim_list.append(temp_ssim)
        lpips_list.append(temp_lpips)
        mae_list.append(temp_mae)
        fsim_list.append(temp_fsim)

        # 保存恢复后的图片
        from torchvision.utils import save_image
        save_image(pred, os.path.join(args.output, name[0]))

        # 保存可视化对比图
        vis_path = os.path.join(args.vis, name[0].replace('.png', '_comparison.png'))
        visualize_results(img_np, pred_np, label_np, vis_path)

        pbar.set_description(f"PSNR: {temp_psnr:.2f}, SSIM: {temp_ssim:.4f}")

    pbar.close()

    # 计算平均值
    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)
    avg_lpips = np.mean(lpips_list)
    avg_mae = np.mean(mae_list)
    avg_fsim = np.mean(fsim_list)

    # 计算标准差
    std_psnr = np.std(psnr_list)
    std_ssim = np.std(ssim_list)
    std_lpips = np.std(lpips_list)
    std_mae = np.std(mae_list)
    std_fsim = np.std(fsim_list)

    # 打印结果
    print(f"\n{'=' * 60}")
    print(f"测试评估结果:")
    print(f"{'=' * 60}")
    print(f"  PSNR:  {avg_psnr:.4f} ± {std_psnr:.4f} dB")
    print(f"  SSIM:  {avg_ssim:.4f} ± {std_ssim:.4f}")
    print(f"  LPIPS: {avg_lpips:.4f} ± {std_lpips:.4f}")
    print(f"  MAE:   {avg_mae:.6f} ± {std_mae:.6f}")
    print(f"  FSIM:  {avg_fsim:.4f} ± {std_fsim:.4f}")
    print(f"{'=' * 60}")
    print(f"\n输出目录:")
    print(f"  恢复图片: {args.output}")
    print(f"  可视化图: {args.vis}")
    print(f"{'=' * 60}\n")

    # 保存详细结果到文件
    results_path = os.path.join(args.output, 'evaluation_results.txt')
    with open(results_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("AdaIR 测试评估结果\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"图片数量: {len(dataset)}\n\n")
        f.write("-" * 60 + "\n")
        f.write("Average Results:\n")
        f.write("-" * 60 + "\n")
        f.write(f"  PSNR:  {avg_psnr:.4f} ± {std_psnr:.4f} dB\n")
        f.write(f"  SSIM:  {avg_ssim:.4f} ± {std_ssim:.4f}\n")
        f.write(f"  LPIPS: {avg_lpips:.4f} ± {std_lpips:.4f}\n")
        f.write(f"  MAE:   {avg_mae:.6f} ± {std_mae:.6f}\n")
        f.write(f"  FSIM:  {avg_fsim:.4f} ± {std_fsim:.4f}\n")
        f.write("-" * 60 + "\n")
        f.write("Per-image Results:\n")
        f.write("-" * 60 + "\n")
        for i, name in enumerate(dataset.names):
            f.write(f"  {name}: PSNR={psnr_list[i]:.2f}, SSIM={ssim_list[i]:.4f}, "
                   f"LPIPS={lpips_list[i]:.4f}, MAE={mae_list[i]:.6f}, FSIM={fsim_list[i]:.4f}\n")
        f.write("=" * 60 + "\n")

    print(f"结果已保存到: {results_path}")

    return {
        'psnr': avg_psnr,
        'ssim': avg_ssim,
        'lpips': avg_lpips,
        'mae': avg_mae,
        'fsim': avg_fsim
    }


if __name__ == '__main__':
    main()
