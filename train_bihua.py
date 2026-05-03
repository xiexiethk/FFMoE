import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset

from utils.dataset_bihua import BihuaDataset
from net.model_hfemoe import AdaIR
from utils.schedulers import LinearWarmupCosineAnnealingLR
from utils.val_utils import compute_psnr_ssim
from options import options as opt
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint

# Batch size
opt.batch_size = 4

# Force GPU 0
opt.cuda = 0

TRAIN_LR = min(opt.lr, 1.5e-4)
EMA_DECAY = 0.999
ADAMW_WEIGHT_DECAY = 1e-4
CACL_ABLATED = opt.ablate_cacl or opt.ablate_training_tricks


def resolve_ablation_name():
    if opt.ablation_name:
        return opt.ablation_name
    if opt.ablate_crack_prior:
        return "wo_crack_prior"
    if opt.ablate_expert_adapter:
        return "wo_expert_adapter"
    if CACL_ABLATED:
        return "wo_cacl"
    return "full_model"


ABLATION_NAME = resolve_ablation_name()
USE_EMA = True
USE_TTA = True
USE_AUX_LOSSES = not CACL_ABLATED

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")


def resolve_split_dir(base_dir, split):
    normalized = os.path.normpath(base_dir)
    parent, leaf = os.path.split(normalized)
    if leaf == 'train':
        return os.path.join(parent, split)
    return normalized


class BihuaValDataset(Dataset):
    def __init__(self, degraded_dir, clean_dir):
        self.degraded_dir = degraded_dir
        self.clean_dir = clean_dir
        clean_files = set(os.listdir(clean_dir))
        self.image_list = []
        for name in sorted(os.listdir(degraded_dir)):
            clean_name = name[len('cracked_'):] if name.startswith('cracked_') else name
            if clean_name in clean_files:
                self.image_list.append((name, clean_name))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        degraded_name, clean_name = self.image_list[idx]
        degraded_path = os.path.join(self.degraded_dir, degraded_name)
        clean_path = os.path.join(self.clean_dir, clean_name)

        degraded_img = np.array(Image.open(degraded_path).convert('RGB'))
        clean_img = np.array(Image.open(clean_path).convert('RGB'))

        degraded_tensor = torch.from_numpy(degraded_img).float().permute(2, 0, 1) / 255.0
        clean_tensor = torch.from_numpy(clean_img).float().permute(2, 0, 1) / 255.0
        return clean_name, degraded_tensor, clean_tensor


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        return torch.sqrt((pred - target).pow(2) + self.eps ** 2).mean()


class FFTLoss(nn.Module):
    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        target_fft = torch.fft.rfft2(target, norm='ortho')
        return (pred_fft.real - target_fft.real).abs().mean() + (pred_fft.imag - target_fft.imag).abs().mean()


class GradientLoss(nn.Module):
    def forward(self, pred, target):
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        return (pred_dx - target_dx).abs().mean() + (pred_dy - target_dy).abs().mean()


def build_ema_avg_fn(decay):
    def ema_avg_fn(avg_param, param, _):
        return avg_param * decay + param * (1.0 - decay)

    return ema_avg_fn


def forward_x4(model, x):
    preds = []
    for dims in (None, (-1,), (-2,), (-2, -1)):
        aug = x if dims is None else torch.flip(x, dims=dims)
        pred = model(aug)
        preds.append(pred if dims is None else torch.flip(pred, dims=dims))
    return torch.stack(preds, dim=0).mean(dim=0)


class AdaIRModelBIHUA(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.use_ema = USE_EMA
        self.use_tta = USE_TTA
        self.use_aux_losses = USE_AUX_LOSSES
        self.net = AdaIR(
            decoder=True,
            use_crack_prior=not opt.ablate_crack_prior,
            use_expert_adapter=not opt.ablate_expert_adapter,
        )
        if self.use_ema:
            self.net_ema = AveragedModel(
                self.net,
                avg_fn=build_ema_avg_fn(EMA_DECAY),
                use_buffers=True,
            )
            self.net_ema.requires_grad_(False)
        else:
            self.net_ema = None
        self.mse_loss = nn.MSELoss()
        self.charbonnier_loss = CharbonnierLoss()
        self.fft_loss = FFTLoss()
        self.gradient_loss = GradientLoss()
        directional_kernels = torch.tensor([
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]],
            [[2.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, -2.0]],
        ], dtype=torch.float32).unsqueeze(1)
        self.register_buffer("directional_kernels", directional_kernels, persistent=False)

    def forward(self, x):
        return self.net(x)

    def forward_eval(self, x):
        if self.net_ema is not None:
            return self.net_ema(x)
        return self.net(x)

    def build_crack_attention(self, degrad_patch):
        gray = degrad_patch.mean(dim=1, keepdim=True)
        directional = F.conv2d(gray, self.directional_kernels, padding=1).abs().sum(dim=1, keepdim=True)
        local_contrast = (gray - F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)).abs()
        width_proxy = (
            F.avg_pool2d(directional, kernel_size=7, stride=1, padding=3) -
            F.avg_pool2d(directional, kernel_size=3, stride=1, padding=1)
        ).abs()
        score = directional + 0.5 * local_contrast + 0.25 * width_proxy
        norm = score.amax(dim=(2, 3), keepdim=True)
        return (score / (norm + 1e-6)).clamp_(0.0, 1.0)

    def training_step(self, batch, batch_idx):
        ([clean_name, de_id], degrad_patch, clean_patch) = batch
        restored = self.net(degrad_patch)

        mse = self.mse_loss(restored, clean_patch)
        if self.use_aux_losses:
            crack_attention = self.build_crack_attention(degrad_patch).detach()
            charbonnier = self.charbonnier_loss(restored, clean_patch)
            sq_error = (restored - clean_patch).pow(2)
            focus_weight = 1.0 + 2.0 * crack_attention
            focus_mse = (sq_error * focus_weight).sum() / (focus_weight.sum() * restored.shape[1] + 1e-6)
            fft = self.fft_loss(restored, clean_patch)
            gradient = self.gradient_loss(restored, clean_patch)
            range_penalty = (F.relu(-restored) + F.relu(restored - 1.0)).mean()

            if self.current_epoch < 20:
                charb_weight = 0.10
                focus_weight_scale = 0.20
                fft_weight = 0.01
                grad_weight = 0.01
            elif self.current_epoch < 80:
                charb_weight = 0.05
                focus_weight_scale = 0.15
                fft_weight = 0.005
                grad_weight = 0.005
            else:
                charb_weight = 0.025
                focus_weight_scale = 0.10
                fft_weight = 0.0025
                grad_weight = 0.0025

            loss = (
                mse
                + charb_weight * charbonnier
                + focus_weight_scale * focus_mse
                + fft_weight * fft
                + grad_weight * gradient
                + 0.05 * range_penalty
            )
        else:
            charbonnier = mse.new_zeros(())
            focus_mse = mse.new_zeros(())
            fft = mse.new_zeros(())
            gradient = mse.new_zeros(())
            range_penalty = mse.new_zeros(())
            loss = mse

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=degrad_patch.size(0))
        self.log("train_mse", mse, prog_bar=False, on_step=False, on_epoch=True, batch_size=degrad_patch.size(0))
        self.log("train_charb", charbonnier, prog_bar=False, on_step=False, on_epoch=True, batch_size=degrad_patch.size(0))
        self.log("train_focus_mse", focus_mse, prog_bar=False, on_step=False, on_epoch=True, batch_size=degrad_patch.size(0))
        self.log("train_fft", fft, prog_bar=False, on_step=False, on_epoch=True, batch_size=degrad_patch.size(0))
        self.log("train_grad", gradient, prog_bar=False, on_step=False, on_epoch=True, batch_size=degrad_patch.size(0))
        self.log("train_range", range_penalty, prog_bar=False, on_step=False, on_epoch=True, batch_size=degrad_patch.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        clean_name, degrad_patch, clean_patch = batch
        eval_model = self.net_ema if self.net_ema is not None else self.net
        if self.use_tta:
            restored = forward_x4(eval_model, degrad_patch)
        else:
            restored = eval_model(degrad_patch)
        psnr, ssim, n = compute_psnr_ssim(restored, clean_patch)
        self.log("val_psnr", psnr, prog_bar=True, on_step=False, on_epoch=True, batch_size=n)
        self.log("val_ssim", ssim, prog_bar=True, on_step=False, on_epoch=True, batch_size=n)

    def on_before_zero_grad(self, optimizer):
        if self.net_ema is not None:
            self.net_ema.update_parameters(self.net)

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.net.parameters(),
            lr=TRAIN_LR,
            betas=(0.9, 0.99),
            weight_decay=ADAMW_WEIGHT_DECAY,
        )
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            warmup_epochs=15,
            max_epochs=opt.epochs
        )
        return [optimizer], [scheduler]


def main():
    print("=" * 50)
    print("AdaIR Training for BIHUA Dataset")
    print("=" * 50)
    print(f"Degraded images: {opt.bihua_degraded_dir}")
    print(f"Clean images: {opt.bihua_clean_dir}")
    print(f"Patch size: {opt.patch_size}")
    print(f"Batch size: {opt.batch_size}")
    print(f"Learning rate: {TRAIN_LR}")
    print(f"Epochs: {opt.epochs}")
    print(f"Ablation: {ABLATION_NAME}")
    print(f"Use crack prior: {not opt.ablate_crack_prior}")
    print(f"Use expert adapter: {not opt.ablate_expert_adapter}")
    print(f"Use CACL: {USE_AUX_LOSSES}")
    print(f"Use EMA: {USE_EMA}")
    print(f"Use x4 validation self-ensemble: {USE_TTA}")
    val_degraded_dir = resolve_split_dir(opt.bihua_degraded_dir, 'val')
    val_clean_dir = resolve_split_dir(opt.bihua_clean_dir, 'val')
    print(f"Validation degraded images: {val_degraded_dir}")
    print(f"Validation clean images: {val_clean_dir}")
    print("=" * 50)

    # Use TensorBoardLogger instead of WandbLogger to avoid login issues
    logger = TensorBoardLogger(save_dir="logs/", name=ABLATION_NAME)

    # Create BIHUA dataset
    trainset = BihuaDataset(opt)
    print(f"Dataset size: {len(trainset)} images")
    valset = BihuaValDataset(val_degraded_dir, val_clean_dir)
    print(f"Validation size: {len(valset)} images")

    checkpoint_callback = ModelCheckpoint(
        dirpath=opt.ckpt_dir,
        filename='epoch={epoch:03d}-val_psnr={val_psnr:.4f}',
        every_n_epochs=1,
        save_top_k=3,
        monitor='val_psnr',
        mode='max',
        save_last=True,
        auto_insert_metric_name=False,
    )

    trainloader = DataLoader(
        trainset,
        batch_size=opt.batch_size,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        num_workers=opt.num_workers
    )
    valloader = DataLoader(
        valset,
        batch_size=1,
        pin_memory=True,
        shuffle=False,
        num_workers=min(4, opt.num_workers)
    )

    model = AdaIRModelBIHUA()

    # Single GPU training
    trainer = pl.Trainer(
        max_epochs=opt.epochs,
        accelerator="gpu",
        devices=[opt.cuda],
        logger=logger,
        log_every_n_steps=10,
        callbacks=[checkpoint_callback],
        gradient_clip_val=0.5,
        gradient_clip_algorithm="norm",
        benchmark=True,
    )

    resume_ckpt = os.path.join(opt.ckpt_dir, "last.ckpt")
    ckpt_path = resume_ckpt if os.path.isfile(resume_ckpt) else None
    if ckpt_path is not None:
        print(f"Resuming from checkpoint: {ckpt_path}")

    trainer.fit(
        model=model,
        train_dataloaders=trainloader,
        val_dataloaders=valloader,
        ckpt_path=ckpt_path,
    )


if __name__ == '__main__':
    main()
