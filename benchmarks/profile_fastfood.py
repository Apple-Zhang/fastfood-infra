"""Run one full Nsight Compute profile of a target Fastfood operation."""

from __future__ import annotations

import argparse
import glob
import shutil
import subprocess
import sys
from pathlib import Path


OPERATIONS = {
    "fwht": ("fwht_local_kernel", "fastfood_fwht(x)"),
    "transform": ("fastfood_transform_single_kernel", "fastfood_transform(x, p)"),
    "transform_row": ("fastfood_transform_register_x_kernel", "fastfood_transform(x, p, block_major=False)"),
    "reduce": ("fastfood_reduce_single_kernel", "fastfood_reduce(x, r, p)"),
    "apply": ("fastfood_apply_single_kernel", "fastfood_apply(x, g, p)"),
}


def find_ncu(explicit: str | None) -> str:
    if explicit:
        return explicit
    executable = shutil.which("ncu.exe")
    if executable:
        return executable
    candidates = glob.glob(
        r"C:\Program Files\NVIDIA Corporation\Nsight Compute *\target\windows-desktop-win7-x64\ncu.exe"
    )
    if candidates:
        return sorted(candidates)[-1]
    executable = shutil.which("ncu")
    if executable:
        return executable
    raise FileNotFoundError("ncu was not found; pass --ncu /path/to/ncu.exe")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=OPERATIONS, default="transform")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--d", type=int, default=4096)
    parser.add_argument("--D", type=int, default=65536)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--launch-skip", type=int, default=3)
    parser.add_argument("--ncu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    ncu = find_ncu(args.ncu)
    kernel, call = OPERATIONS[args.op]
    code = (
        "import torch; "
        "from fastfood import fastfood_fwht, fastfood_transform, fastfood_reduce, "
        "fastfood_apply, make_rbf_fastfood_params; "
        f"p=make_rbf_fastfood_params({args.d},{args.D},{args.gamma},{args.seed}); "
        f"x=torch.randn({args.batch},{args.d},device='cuda'); "
        f"r=torch.randn({args.batch},device='cuda'); "
        f"g=torch.randn({args.D},device='cuda'); "
        f"[{call} for _ in range({args.launch_skip + 1})]"
    )
    command = [
        ncu,
        "--set",
        "full",
        "--kernel-name",
        f"regex:{kernel}",
        "--launch-skip",
        str(args.launch_skip),
        "--launch-count",
        "1",
    ]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--force-overwrite", "--export", str(args.output.resolve())])
    command.extend([sys.executable, "-c", code])
    print(" ".join(command))
    completed = subprocess.run(command)
    if completed.returncode:
        raise SystemExit(
            f"ncu failed with exit code {completed.returncode}; no performance counters were verified"
        )


if __name__ == "__main__":
    main()
