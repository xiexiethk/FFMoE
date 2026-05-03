import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
BASE_SCRIPT = PROJECT_DIR / "train_bihua.py"


ABLATIONS = {
    "wo_crack_prior": {
        "flags": ["--ablate_crack_prior"],
        "tag": "wo_crack_prior",
    },
    "wo_expert_adapter": {
        "flags": ["--ablate_expert_adapter"],
        "tag": "wo_expert_adapter",
    },
    "wo_cacl": {
        "flags": ["--ablate_cacl"],
        "tag": "wo_cacl",
    },
}


def build_command(name, epochs, suffix, unknown):
    spec = ABLATIONS[name]
    ckpt_dir = f"AdaIR_ablation_{spec['tag']}_{suffix}"
    cmd = [
        sys.executable,
        "-u",
        str(BASE_SCRIPT),
        "--epochs",
        str(epochs),
        "--ckpt_dir",
        ckpt_dir,
        "--ablation_name",
        spec["tag"],
    ]
    cmd.extend(spec["flags"])
    cmd.extend(unknown)
    return cmd, ckpt_dir


def main():
    parser = argparse.ArgumentParser(description="Launch BIHUA ablation experiments.")
    parser.add_argument(
        "--run",
        choices=["all", *ABLATIONS.keys()],
        default="all",
        help="Choose a single ablation or launch all.",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1,2",
        help="Comma-separated physical GPU ids. When --run=all, the first three ids are used.",
    )
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs.")
    parser.add_argument(
        "--suffix",
        type=str,
        default=datetime.now().strftime("%Y%m%d"),
        help="Suffix appended to checkpoint directories.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Print commands without launching.")
    args, unknown = parser.parse_known_args()

    gpu_list = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    run_names = list(ABLATIONS.keys()) if args.run == "all" else [args.run]

    if len(gpu_list) < len(run_names):
        raise SystemExit(f"Need at least {len(run_names)} GPU ids, got {len(gpu_list)}.")

    procs = []
    for idx, name in enumerate(run_names):
        cmd, ckpt_dir = build_command(name, args.epochs, args.suffix, unknown)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_list[idx]
        print(f"[{name}] GPU={gpu_list[idx]} ckpt_dir={ckpt_dir}")
        print("  Command:", " ".join(cmd))
        if not args.dry_run:
            proc = subprocess.Popen(cmd, cwd=str(PROJECT_DIR), env=env)
            procs.append((name, proc))

    if args.dry_run:
        return

    failed = []
    for name, proc in procs:
        ret = proc.wait()
        if ret != 0:
            failed.append((name, ret))

    if failed:
        msg = ", ".join(f"{name} (code {ret})" for name, ret in failed)
        raise SystemExit(f"Ablation runs failed: {msg}")


if __name__ == "__main__":
    main()
