"""Benchmark Fastfood, materialized, dense-RFF, and exact-RBF paths on CUDA."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from fastfood import (
    exact_rbf_matvec,
    fastfood_apply,
    fastfood_fwht,
    fastfood_reduce,
    fastfood_transform,
    make_rbf_fastfood_params,
)


def measure(function, warmup: int, repeat: int) -> dict[str, float]:
    for _ in range(warmup):
        function()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
    for index in range(repeat):
        starts[index].record()
        function()
        ends[index].record()
    torch.cuda.synchronize()
    times_us = [starts[i].elapsed_time(ends[i]) * 1000.0 for i in range(repeat)]
    return {
        "median_us": statistics.median(times_us),
        "mean_us": statistics.fmean(times_us),
        "min_us": min(times_us),
    }


def memory_and_flop_model(
    operation: str,
    batch: int,
    d: int,
    D: int,
    N: int,
) -> tuple[int, int]:
    K = D // N
    log_n = int(math.log2(N))
    fastfood_flops = 2 * batch * D * log_n + 6 * batch * D
    if operation == "fwht":
        return 4 * (2 * batch * N), batch * N * log_n
    if operation == "fastfood_transform_row":
        return 4 * (batch * d + batch * D), fastfood_flops
    if operation == "fastfood_transform":
        return 4 * (K * batch * d + batch * D), fastfood_flops
    if operation == "fastfood_reduce":
        return 4 * (K * batch * d + batch + batch * D), fastfood_flops + 2 * batch * D
    if operation == "fastfood_apply":
        return (
            4 * (K * batch * d + batch * D + 2 * K * batch + batch),
            fastfood_flops + 2 * batch * D,
        )
    if operation == "materialized_reduce":
        return 4 * (K * batch * d + 2 * batch * D + batch + D), fastfood_flops + 2 * batch * D
    if operation == "materialized_apply":
        return 4 * (K * batch * d + 2 * batch * D + D + batch), fastfood_flops + 2 * batch * D
    if operation == "dense_rff_gemm":
        return 4 * (d * D + batch * d + batch * D), 2 * batch * d * D + 3 * batch * D
    if operation == "exact_rbf_matvec":
        tiles = (batch + 127) // 128
        return 4 * (2 * tiles * batch * d + tiles * batch + batch), batch * batch * (3 * d + 3)
    raise KeyError(operation)


def print_table(rows: list[dict]) -> None:
    columns = [
        ("gpu", "GPU"),
        ("cc", "CC"),
        ("d", "d"),
        ("D", "D"),
        ("B", "B"),
        ("dtype", "dtype"),
        ("operation", "operation"),
        ("median_us", "median_us"),
        ("mean_us", "mean_us"),
        ("min_us", "min_us"),
        ("gbps", "GB/s"),
        ("gflops", "GFLOP/s"),
        ("materializes_phi", "Phi"),
        ("speedup", "speedup"),
    ]
    formatted = []
    for row in rows:
        formatted.append({
            key: f"{row[key]:.2f}" if key in {"median_us", "mean_us", "min_us", "gbps", "gflops", "speedup"} and isinstance(row[key], float)
            else ("-" if row[key] is None else str(row[key]))
            for key, _ in columns
        })
    widths = {
        key: max(len(label), *(len(row[key]) for row in formatted))
        for key, label in columns
    }
    header = " | ".join(label.ljust(widths[key]) for key, label in columns)
    print(header)
    print("-+-".join("-" * widths[key] for key, _ in columns))
    for row in formatted:
        print(" | ".join(row[key].ljust(widths[key]) for key, _ in columns))


def run_autotune(x, r, g, params, warmup: int, repeat: int) -> None:
    candidates = []
    for threads in (256, 512, 1024):
        latency = measure(
            lambda: fastfood_transform(x, params, block_major=True, threads=threads),
            warmup,
            repeat,
        )["median_us"]
        candidates.append((latency, "transform_block", {"threads": threads}))
        latency = measure(
            lambda: fastfood_apply(x, g, params, block_major=True, threads=threads),
            warmup,
            repeat,
        )["median_us"]
        candidates.append((latency, "apply_block", {"threads": threads}))
    for rows_per_tile in (1, 2, 4):
        for threads in (512, 1024):
            latency = measure(
                lambda: fastfood_reduce(
                    x, r, params, rows_per_tile=rows_per_tile, threads=threads
                ),
                warmup,
                repeat,
            )["median_us"]
            candidates.append((latency, "reduce", {"rows_per_tile": rows_per_tile, "threads": threads}))
    for operation in ("transform_block", "apply_block", "reduce"):
        latency, _, config = min(
            (item for item in candidates if item[1] == operation),
            key=lambda item: item[0],
        )
        print(f"autotune B={x.shape[0]} {operation}: {latency:.2f} us, {config}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=int, default=4096)
    parser.add_argument("--D", type=int, default=65536)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--skip-exact", action="store_true")
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 20 or args.repeat < 100:
        parser.error("benchmark reporting requires warmup >= 20 and repeat >= 100")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    params = make_rbf_fastfood_params(args.d, args.D, args.gamma, args.seed, device="cuda")
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    dense_projection = None
    dense_bias = None
    if not args.skip_dense:
        dense_projection = torch.randn(
            args.d,
            args.D,
            device=device,
            dtype=torch.float32,
            generator=generator,
        ).mul_(math.sqrt(2.0 * args.gamma))
        dense_bias = 2.0 * math.pi * torch.rand(
            args.D, device=device, dtype=torch.float32, generator=generator
        )

    rows = []
    for batch in args.batch_sizes:
        x = torch.randn(batch, args.d, device=device, generator=generator)
        r = torch.randn(batch, device=device, generator=generator)
        g = torch.randn(args.D, device=device, generator=generator)
        if args.autotune:
            run_autotune(x, r, g, params, args.warmup, args.repeat)

        fwht_input = x.new_zeros(batch, params.N)
        fwht_input[:, : args.d] = x
        operations = {
            "fwht": lambda: fastfood_fwht(fwht_input),
            "fastfood_transform_row": lambda: fastfood_transform(x, params, block_major=False),
            "fastfood_transform": lambda: fastfood_transform(x, params, block_major=True),
            "fastfood_reduce": lambda: fastfood_reduce(x, r, params),
            "fastfood_apply": lambda: fastfood_apply(x, g, params),
            "materialized_reduce": lambda: fastfood_transform(x, params).T @ r,
            "materialized_apply": lambda: fastfood_transform(x, params) @ g,
        }
        if dense_projection is not None:
            operations["dense_rff_gemm"] = lambda: math.sqrt(2.0 / args.D) * torch.cos(
                x @ dense_projection + dense_bias
            )
        if not args.skip_exact:
            operations["exact_rbf_matvec"] = lambda: exact_rbf_matvec(
                x, x, r, args.gamma, block_size=128
            )

        latencies = {name: measure(function, args.warmup, args.repeat) for name, function in operations.items()}
        for name, latency in latencies.items():
            byte_count, flop_count = memory_and_flop_model(name, batch, args.d, args.D, params.N)
            median_seconds = latency["median_us"] * 1e-6
            speedup = None
            if name.startswith("fastfood_transform") and "dense_rff_gemm" in latencies:
                speedup = latencies["dense_rff_gemm"]["median_us"] / latency["median_us"]
            elif name == "fastfood_reduce":
                speedup = latencies["materialized_reduce"]["median_us"] / latency["median_us"]
            elif name == "fastfood_apply":
                speedup = latencies["materialized_apply"]["median_us"] / latency["median_us"]
            rows.append({
                "gpu": properties.name,
                "cc": f"{properties.major}.{properties.minor}",
                "d": args.d,
                "D": args.D,
                "B": batch,
                "dtype": "FP32",
                "operation": name,
                **latency,
                "gbps": byte_count / median_seconds / 1e9,
                "gflops": flop_count / median_seconds / 1e9,
                "materializes_phi": name in {
                    "fastfood_transform_row",
                    "fastfood_transform",
                    "materialized_reduce",
                    "materialized_apply",
                    "dense_rff_gemm",
                },
                "speedup": speedup,
                "modeled_bytes": byte_count,
                "modeled_flops": flop_count,
            })
        print_table(rows[-len(latencies):])

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": {
                "gpu": properties.name,
                "compute_capability": f"{properties.major}.{properties.minor}",
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "seed": args.seed,
                "gamma": args.gamma,
                "warmup": args.warmup,
                "repeat": args.repeat,
                "tf32": False,
                "traffic_model": "logical global bytes; parameter reads and cache effects excluded",
                "flop_model": "two FWHTs plus six feature ops; cosine counts as one effective FLOP",
            },
            "rows": rows,
        }
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
