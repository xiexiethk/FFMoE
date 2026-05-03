# FFMoE: Crack-aware Hybrid AdaIR Backbone for BIHUA

This repository contains the official implementation of the **FFMoE** (High-Frequency Expert Mixture of Experts) model, a state-of-the-art crack-aware hybrid AdaIR backbone specifically designed for the **BIHUA** dataset. It addresses complex degradations in mural images (such as cracks, fading, and noise) by leveraging a unique combination of explicit crack prior extraction, frequency domain separation, and a dynamic Mixture of Experts (MoE) system.

## 🚀 Features
- **Crack Prior Extractor**: Explicitly extracts directional crack structures to guide the restoration process using built-in directional kernels.
- **Crack-Aware Fusion**: Dynamically merges hierarchical features utilizing spatial gates generated from crack priors, ensuring degraded regions receive higher attention.
- **Frequency Domain Separation (FFT)**: Separates high-frequency (texture/cracks) and low-frequency (color/background) components for targeted cross-attention processing.
- **Mixture of Experts (MoE) Adapter**: A dynamic routing module that assigns features to 4 specialized experts (`local`, `directional`, `dilated`, `texture`) based on degradation statistics.

## 📁 Project Structure
- `net/model_hfemoe.py`: Core architecture of the AdaIR (FFMoE) model.
- `train_bihua.py`: Main PyTorch Lightning training script for the BIHUA dataset.
- `train_bihua_full.py`: Wrapper script to launch the full model training easily.
- `train_bihua_ablations.py`: Wrapper script to run ablation studies on multiple GPUs concurrently.
- `evaluate_adair.py`: Comprehensive evaluation script calculating PSNR, SSIM, LPIPS, MAE, and FSIM.
- `options.py`: Contains configuration parameters for training and testing.
- `utils/`: Dataset loaders, loss functions, learning rate schedulers, and metrics computation.

## ⚙️ Installation
Requirements:
- Python 3.8+
- PyTorch (with CUDA support)
- PyTorch Lightning
- TensorBoard
- `lpips`, `scikit-image`, `scipy` (for evaluation)

You can set up the environment using the provided YAML file:
```bash
conda env create -f env.yaml
conda activate AdaIR
```

## 🛠️ Training

### Full Model Training
To train the full FFMoE model on the BIHUA dataset, run:
```bash
python train_bihua_full.py --gpu 0 --epochs 150
```
This wrapper automatically configures parameters and saves checkpoints under the `AdaIR_hfemoe_full_*` directory.

### Ablation Studies
To launch ablation studies across multiple GPUs, use:
```bash
python train_bihua_ablations.py --run all --gpus 0,1,2 --epochs 150
```
This command concurrently trains three variations:
1. `wo_crack_prior`: Disables explicit crack prior extraction.
2. `wo_expert_adapter`: Disables the MoE frequency degradation adapter.
3. `wo_cacl`: Disables the Crack-Aware Composite Loss (trains with standard MSE only).

*(You can also run a specific ablation by replacing `--run all` with `--run wo_crack_prior` etc.)*

## 🧪 Evaluation
Use the `evaluate_adair.py` script to test your trained model and calculate quantitative metrics. It also generates side-by-side visual comparisons.

```bash
python evaluate_adair.py \
    --model_path <path_to_checkpoint>.ckpt \
    --degraded_dir <path_to_test_degraded_images> \
    --original_dir <path_to_test_clean_images> \
    --output ./test_results \
    --vis ./visualization \
    --gpu 0
```

### Metrics Computed:
- **PSNR** & **SSIM**: Standard objective image restoration metrics.
- **LPIPS**: Learned Perceptual Image Patch Similarity for human perceptual alignment.
- **MAE**: Mean Absolute Error.
- **FSIM**: Feature Similarity Index (based on phase congruency).

## 📝 Configuration
Dataset paths and hyper-parameters are centrally managed in `options.py`. By default, the BIHUA dataset paths are expected at `/data/sbb/Projects/BIHUA/...`. Please modify `options.py` or pass them as arguments to match your local setup.

## 📚 Acknowledgements
The codebase is built upon the baseline AdaIR architecture with significant enhancements (HFEMoE, Crack-Aware Loss, Directional Prior) tailored for the restoration of complex degraded murals.