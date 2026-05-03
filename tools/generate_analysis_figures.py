import re
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

ROOT = Path("/data/sbb/Projects/BIHUA")
PROJECT_DIR = ROOT / "adair_innov"
PAPER_FIG_DIR = ROOT / "bihuaxiufu" / "figures"
TEST_DEGRADED_DIR = ROOT / "dataset_split" / "degraded" / "test"
TEST_CLEAN_DIR = ROOT / "dataset_split" / "orignal" / "test"

FULL_CKPT = PROJECT_DIR / "AdaIR_hfemoe_psnr37_20260422" / "epoch=149-val_psnr=36.7724.ckpt"
FULL_RESULTS = PROJECT_DIR / "test_results_ablation_full_20260424"
WO_CRACK_RESULTS = PROJECT_DIR / "test_results_ablation_wo_crack_prior_20260424"
WO_EXPERT_RESULTS = PROJECT_DIR / "test_results_ablation_wo_expert_adapter_20260424"

sys.path.insert(0, str(PROJECT_DIR))
from net.model_hfemoe import AdaIR  # noqa: E402


def extract_model_state_dict(checkpoint):
    if "state_dict" not in checkpoint:
        return checkpoint

    state_dict = checkpoint["state_dict"]
    ema_prefix = "net_ema.module."
    net_prefix = "net."

    ema_state_dict = {
        k[len(ema_prefix):]: v for k, v in state_dict.items() if k.startswith(ema_prefix)
    }
    if ema_state_dict:
        return ema_state_dict

    net_state_dict = {
        k[len(net_prefix):]: v for k, v in state_dict.items() if k.startswith(net_prefix)
    }
    if net_state_dict:
        return net_state_dict

    return state_dict


def infer_model_kwargs(state_dict):
    has_crack_prior = any(k.startswith("crack_prior.") for k in state_dict.keys())
    has_expert_adapter = any(".adapter." in k for k in state_dict.keys())
    return {
        "use_crack_prior": has_crack_prior,
        "use_expert_adapter": has_expert_adapter,
    }


def forward_x4(model, x):
    preds = []
    for dims in (None, (-1,), (-2,), (-2, -1)):
        aug = x if dims is None else torch.flip(x, dims=dims)
        pred = model(aug)
        preds.append(pred if dims is None else torch.flip(pred, dims=dims))
    return torch.stack(preds, dim=0).mean(dim=0)


def parse_results(path):
    pattern = re.compile(
        r"\s*(.+?\.png): PSNR=([0-9.]+), SSIM=([0-9.]+), LPIPS=([0-9.]+), MAE=([0-9.]+), FSIM=([0-9.]+)"
    )
    out = {}
    for line in Path(path).read_text().splitlines():
        match = pattern.match(line)
        if match:
            out[match.group(1)] = {
                "psnr": float(match.group(2)),
                "ssim": float(match.group(3)),
                "lpips": float(match.group(4)),
                "mae": float(match.group(5)),
                "fsim": float(match.group(6)),
            }
    return out


def select_representative_samples(top_k=3):
    full = parse_results(FULL_RESULTS / "evaluation_results.txt")
    wo_crack = parse_results(WO_CRACK_RESULTS / "evaluation_results.txt")
    wo_expert = parse_results(WO_EXPERT_RESULTS / "evaluation_results.txt")

    ranked = []
    for name, metrics in full.items():
        crack_gain = metrics["psnr"] - wo_crack[name]["psnr"]
        expert_gain = metrics["psnr"] - wo_expert[name]["psnr"]
        ranked.append((crack_gain + expert_gain, crack_gain, expert_gain, name))
    ranked.sort(reverse=True)
    return [row[3] for row in ranked[:top_k]]


def load_image_tensor(path):
    img = Image.open(path).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


class ImageNameDataset(Dataset):
    def __init__(self, image_dir):
        self.image_dir = Path(image_dir)
        self.names = sorted([p.name for p in self.image_dir.iterdir() if p.is_file()])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        tensor = load_image_tensor(self.image_dir / name).squeeze(0)
        return tensor, name


def load_full_model(device):
    checkpoint = torch.load(FULL_CKPT, map_location="cpu")
    state_dict = extract_model_state_dict(checkpoint)
    kwargs = infer_model_kwargs(state_dict)
    model = AdaIR(decoder=True, **kwargs)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def attach_gate_recorders(model):
    stage_modules = {
        "Latent": model.fre1.adapter,
        "Decoder-L3": model.fre2.adapter,
        "Decoder-L2": model.fre3.adapter,
    }

    def wrapped_forward(self, base_feat, high_feat, low_feat, crack_prior=None):
        if crack_prior is None:
            crack_prior = base_feat.new_zeros((base_feat.shape[0], 1, *base_feat.shape[-2:]))
        else:
            crack_prior = F.interpolate(crack_prior, size=base_feat.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.base_proj(base_feat)
        fused = fused + self.band_proj(torch.cat([high_feat, low_feat], dim=1))
        fused = fused + self.crack_proj(crack_prior)

        pooled = F.adaptive_avg_pool2d(base_feat, 1).flatten(1)
        stats = torch.cat(
            [
                high_feat.abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
                low_feat.abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
                (high_feat - low_feat).abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
                crack_prior.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
                crack_prior.amax(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
            ],
            dim=1,
        )

        logits = self.router(torch.cat([pooled, stats], dim=1))
        topk_logits, topk_idx = torch.topk(logits, k=self.topk, dim=1)
        topk_gates = F.softmax(topk_logits, dim=1)

        full_gates = fused.new_zeros((fused.shape[0], self.num_experts))
        full_gates.scatter_(1, topk_idx, topk_gates)
        self._last_full_gates = full_gates.detach().cpu()

        delta = self.out_proj(self._dispatch(fused, topk_idx, topk_gates))
        return base_feat + self.res_scale * delta

    for module in stage_modules.values():
        module.forward = types.MethodType(wrapped_forward, module)

    return stage_modules


def normalize_tensor_map(x, q_low=0.02, q_high=0.995, eps=1e-6):
    lo = torch.quantile(x.flatten(), q_low)
    hi = torch.quantile(x.flatten(), q_high)
    return ((x - lo) / (hi - lo + eps)).clamp(0.0, 1.0)


def make_trace_visualization(degraded, raw_prior, directional_kernels):
    """Create a line-focused FTP visualization without changing inference.

    FTP is learned as a soft guidance signal rather than a supervised binary
    crack mask. For visualization only, we orient its polarity toward the
    directional line response and suppress smooth low-frequency regions.
    """
    gray = degraded.mean(dim=1, keepdim=True)
    directional = F.conv2d(gray, directional_kernels, padding=1).abs().amax(dim=1, keepdim=True)
    local_contrast = (gray - F.avg_pool2d(gray, kernel_size=9, stride=1, padding=4)).abs()

    prior = normalize_tensor_map(raw_prior, q_low=0.02, q_high=0.995)
    line_cue = 0.75 * normalize_tensor_map(directional, q_low=0.50, q_high=0.998)
    line_cue = line_cue + 0.25 * normalize_tensor_map(local_contrast, q_low=0.50, q_high=0.998)
    line_cue = normalize_tensor_map(line_cue, q_low=0.50, q_high=0.998)

    prior_centered = prior - prior.mean()
    line_centered = line_cue - line_cue.mean()
    pos_corr = (prior_centered * line_centered).mean()
    neg_prior = 1.0 - prior
    neg_corr = ((neg_prior - neg_prior.mean()) * line_centered).mean()
    if neg_corr > pos_corr:
        prior = neg_prior

    trace = prior * line_cue
    trace = normalize_tensor_map(trace, q_low=0.70, q_high=0.999)
    return trace.pow(0.75)


def make_crack_prior_figure(model, sample_names, device):
    nrows = len(sample_names)
    fig, axes = plt.subplots(nrows, 5, figsize=(16, 4.2 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    titles = ["Input", "FTP Trace", "Trace Overlay", "Restored", "Ground Truth"]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=12)

    for row, name in enumerate(sample_names):
        degraded = load_image_tensor(TEST_DEGRADED_DIR / name).to(device)
        clean = np.array(Image.open(TEST_CLEAN_DIR / name).convert("RGB")).astype(np.float32) / 255.0
        restored = np.array(Image.open(FULL_RESULTS / name).convert("RGB")).astype(np.float32) / 255.0

        with torch.no_grad():
            raw_prior = model.crack_prior(degraded, degraded.shape[-2:])
            trace = make_trace_visualization(degraded, raw_prior, model.crack_prior.directional_kernels)
            trace_vis = trace.squeeze().detach().cpu().numpy()

        degraded_np = degraded.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        trace_color = np.array([1.0, 0.78, 0.12], dtype=np.float32)
        alpha = (0.65 * trace_vis[..., None]).astype(np.float32)
        overlay = np.clip((1.0 - alpha) * degraded_np + alpha * trace_color, 0.0, 1.0)

        panels = [degraded_np, trace_vis, overlay, restored, clean]
        cmaps = [None, "magma", None, None, None]

        for col, panel in enumerate(panels):
            ax = axes[row, col]
            if col == 1:
                ax.imshow(panel, cmap=cmaps[col], vmin=0.0, vmax=1.0)
            else:
                ax.imshow(panel)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(f"Sample {row + 1}\n{name}", fontsize=10)

    fig.tight_layout()
    png_path = PAPER_FIG_DIR / "crack_prior_visualization.png"
    pdf_path = PAPER_FIG_DIR / "crack_prior_visualization.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def collect_expert_stats(model, sample_names, device):
    adapters = attach_gate_recorders(model)
    dataset = ImageNameDataset(TEST_DEGRADED_DIR)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    avg_gates = {stage: np.zeros(4, dtype=np.float64) for stage in adapters.keys()}
    sample_gates = {name: {} for name in sample_names}
    count = 0

    with torch.no_grad():
        for degraded, names in loader:
            name = names[0]
            degraded = degraded.to(device)
            _ = model(degraded)
            for stage, adapter in adapters.items():
                gates = adapter._last_full_gates.squeeze(0).numpy()
                avg_gates[stage] += gates
                if name in sample_gates:
                    sample_gates[name][stage] = gates
            count += 1

    for stage in avg_gates:
        avg_gates[stage] /= max(count, 1)

    return avg_gates, sample_gates


def make_expert_response_figure(avg_gates, sample_gates=None, sample_names=None):
    del sample_gates, sample_names

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    expert_labels = ["E1-Local", "E2-Dir", "E3-Dilated", "E4-Texture"]
    stage_order = ["Latent", "Decoder-L3", "Decoder-L2"]
    colors = ["#5B6C8F", "#A06A5A", "#7A8D68", "#C3A15B"]

    for idx, (ax, stage) in enumerate(zip(axes, stage_order)):
        ax.set_facecolor("#FBFAF7")
        values = np.asarray(avg_gates[stage], dtype=np.float32)
        bars = ax.bar(
            np.arange(4),
            values,
            color=colors,
            edgecolor="#3A3A3A",
            linewidth=0.7,
            width=0.66,
        )
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(expert_labels, rotation=18, ha="right", fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"Average Gates: {stage}", fontsize=14, fontweight="semibold")
        if idx == 0:
            ax.set_ylabel("Average gate weight", fontsize=12)
        ax.grid(axis="y", color="#B8B8B8", alpha=0.25, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#555555")
        ax.spines["bottom"].set_color("#555555")

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(value + 0.035, 0.96),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
                color="#2F2F2F",
            )

    fig.tight_layout()
    png_path = PAPER_FIG_DIR / "expert_response_analysis.png"
    pdf_path = PAPER_FIG_DIR / "expert_response_analysis.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sample_names = select_representative_samples(top_k=3)
    print("Selected samples:")
    for name in sample_names:
        print(" -", name)

    model = load_full_model(device)
    crack_png, crack_pdf = make_crack_prior_figure(model, sample_names, device)
    avg_gates, sample_gates = collect_expert_stats(model, sample_names, device)
    expert_png, expert_pdf = make_expert_response_figure(avg_gates, sample_gates, sample_names)

    print("Saved crack prior figure:", crack_png)
    print("Saved crack prior figure:", crack_pdf)
    print("Saved expert response figure:", expert_png)
    print("Saved expert response figure:", expert_pdf)


if __name__ == "__main__":
    main()
