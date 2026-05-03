import os
import random
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor
from utils.image_utils import random_augmentation
from utils.degradation_utils import Degradation


class BihuaDataset(Dataset):
    """Dataset for BIHUA cracked image restoration.

    Args:
        args: Arguments containing paths to data
        de_type: degradation type (default: 'bihua')
    """
    def __init__(self, args, de_type='bihua'):
        super(BihuaDataset, self).__init__()
        self.args = args
        self.de_type = de_type
        self.de_id = 5  # Use deblur id as base, but we'll handle differently

        self.degraded_dir = args.bihua_degraded_dir  # cracked images
        self.clean_dir = args.bihua_clean_dir       # original images

        # Get all image files from cracked folder
        cracked_files = os.listdir(self.degraded_dir)

        # Build a set of clean filenames (strip cracked_ prefix if present)
        clean_files = set()
        for f in os.listdir(self.clean_dir):
            clean_files.add(f)

        # Only keep cracked files that have matching clean files
        self.image_list = []
        for f in cracked_files:
            clean_name = f
            if f.startswith('cracked_'):
                clean_name = f[len('cracked_'):]
            if clean_name in clean_files:
                self.image_list.append(f)

        self.num_images = len(self.image_list)
        print(f"Total BIHUA Images (matched pairs): {self.num_images}")

        self.patch_size = args.patch_size
        self.crack_focus_prob = 0.7
        self.top_window_ratio = 0.2
        self.sample_stride = max(self.patch_size // 4, 16)
        self.directional_kernels = torch.tensor([
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]],
            [[2.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, -2.0]],
        ], dtype=torch.float32).unsqueeze(1)
        self.toTensor = ToTensor()

    def _get_clean_name(self, degraded_name):
        """Get clean image path from degraded image name.

        cracked: cracked_1_Snipaste_2025-02-15_23-27-55.png
        original: 1_Snipaste_2025-02-15_23-27-55.png
        So we need to strip 'cracked_' prefix.
        """
        if degraded_name.startswith('cracked_'):
            return degraded_name[len('cracked_'):]
        return degraded_name

    def __getitem__(self, idx):
        degraded_name = self.image_list[idx]
        clean_name = self._get_clean_name(degraded_name)

        # Load images
        degraded_path = os.path.join(self.degraded_dir, degraded_name)
        clean_path = os.path.join(self.clean_dir, clean_name)

        degraded_img = np.array(Image.open(degraded_path).convert('RGB'))
        clean_img = np.array(Image.open(clean_path).convert('RGB'))

        # Crop patches with random augmentation
        degrad_patch, clean_patch = self._crop_patch(degraded_img, clean_img)
        degrad_patch, clean_patch = random_augmentation(degrad_patch, clean_patch)

        # Convert to tensor
        clean_patch = self.toTensor(clean_patch)
        degrad_patch = self.toTensor(degrad_patch)

        return [clean_name, self.de_id], degrad_patch, clean_patch

    def _random_crop_coords(self, height, width):
        max_h = max(height - self.patch_size, 0)
        max_w = max(width - self.patch_size, 0)
        ind_h = 0 if max_h == 0 else random.randint(0, max_h)
        ind_w = 0 if max_w == 0 else random.randint(0, max_w)
        return ind_h, ind_w

    def _guided_crop_coords(self, degraded_img):
        height, width = degraded_img.shape[:2]
        if height <= self.patch_size or width <= self.patch_size:
            return 0, 0

        with torch.no_grad():
            gray = torch.from_numpy(degraded_img).float().mean(dim=2, keepdim=False) / 255.0
            gray = gray.unsqueeze(0).unsqueeze(0)

            directional = F.conv2d(gray, self.directional_kernels, padding=1).abs().sum(dim=1, keepdim=True)
            local_contrast = (gray - F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)).abs()
            width_proxy = (
                F.avg_pool2d(directional, kernel_size=7, stride=1, padding=3) -
                F.avg_pool2d(directional, kernel_size=3, stride=1, padding=1)
            ).abs()
            score = directional + 0.5 * local_contrast + 0.25 * width_proxy

            pooled = F.avg_pool2d(score, kernel_size=self.patch_size, stride=self.sample_stride)
            if pooled.numel() == 0:
                return self._random_crop_coords(height, width)

            flat = pooled.flatten()
            topk = max(1, int(flat.numel() * self.top_window_ratio))
            _, top_idx = torch.topk(flat, k=topk)
            choice = top_idx[random.randrange(topk)].item()
            grid_w = pooled.shape[-1]
            grid_h_idx = choice // grid_w
            grid_w_idx = choice % grid_w

            ind_h = min(int(grid_h_idx * self.sample_stride), height - self.patch_size)
            ind_w = min(int(grid_w_idx * self.sample_stride), width - self.patch_size)

        max_jitter_h = max(min(self.sample_stride - 1, height - self.patch_size - ind_h), 0)
        max_jitter_w = max(min(self.sample_stride - 1, width - self.patch_size - ind_w), 0)
        if max_jitter_h > 0:
            ind_h += random.randint(0, max_jitter_h)
        if max_jitter_w > 0:
            ind_w += random.randint(0, max_jitter_w)
        return ind_h, ind_w

    def _crop_patch(self, img_1, img_2):
        """Crop a patch, favoring crack-rich regions without using masks."""
        height, width = img_1.shape[:2]
        if random.random() < self.crack_focus_prob:
            ind_h, ind_w = self._guided_crop_coords(img_1)
        else:
            ind_h, ind_w = self._random_crop_coords(height, width)

        patch_1 = img_1[ind_h:ind_h + self.patch_size, ind_w:ind_w + self.patch_size]
        patch_2 = img_2[ind_h:ind_h + self.patch_size, ind_w:ind_w + self.patch_size]
        return patch_1, patch_2

    def __len__(self):
        return self.num_images
