import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
BASE_SCRIPT = PROJECT_DIR / "train_bihua.py"


def main():
    parser = argparse.ArgumentParser(description="Launch the full BIHUA training run.")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU id to use via CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs.")
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=f"AdaIR_hfemoe_full_{datetime.now().strftime('%Y%m%d')}",
        help="Checkpoint directory name.",
    )
    parser.add_argument(
        "--ablation_name",
        type=str,
        default="full_model",
        help="Logging tag passed to train_bihua.py.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Print the command without launching training.")
    args, unknown = parser.parse_known_args()

    cmd = [
        sys.executable,
        "-u",
        str(BASE_SCRIPT),
        "--epochs",
        str(args.epochs),
        "--ckpt_dir",
        args.ckpt_dir,
        "--ablation_name",
        args.ablation_name,
    ]
    cmd.extend(unknown)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    print("Launching full BIHUA training:")
    print("  GPU:", args.gpu)
    print("  Command:", " ".join(cmd))
    if args.dry_run:
        return

    subprocess.run(cmd, cwd=str(PROJECT_DIR), env=env, check=True)


if __name__ == "__main__":
    main()
