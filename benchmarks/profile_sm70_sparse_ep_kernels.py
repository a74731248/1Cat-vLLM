#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attribute the CUDA kernels of the SM70 sparse expert parallel backend.

``profile_sm70_sparse_ep.py`` shows that the sparse backend launches 81 CUDA
kernels per dispatch and combine round while the ``allgather_reducescatter``
(AgRs) backend launches 2. This script answers *where* the extra kernels
come from.

The routing layout is the dominant part of the difference, and it can be
measured on a single GPU: the layout only needs the expert ownership map and
the router output, never the peer ranks. The script therefore runs the
layout builder of the sparse backend with a stub communicator and counts the
CUDA kernels of the reference implementation and of the fused one.

The counter is classified by the kernel template name, because the layout is
expressed as a chain of ATen operators and every operator is one launch. The
raw per kernel counts are written to the output file as well, so the
classification can be checked.

Example:
    .venv/bin/python benchmarks/profile_sm70_sparse_ep_kernels.py \
        --world-size 4 --tokens-per-rank 16 --top-k 8 \
        --num-global-experts 256 --output-json sm70-sparse-ep-kernels.json
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile

from vllm.distributed.device_communicators.all2all import (
    Sm70SparseTokenAll2AllManager,
)

# The kernel template name of a category is matched as a substring. The order
# matters, the first match wins.
_KERNEL_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("sort", ("radixSort", "Sort")),
    ("scan", ("DeviceScan",)),
    ("fill", ("FillFunctor",)),
    ("compare", ("BinaryFunctor",)),
    ("cast", ("AUnaryFunctor",)),
    ("where", ("where",)),
    ("count", ("reduce_kernel", "CUDAFunctorOnSelf_add", "CUDAFunctor_add")),
    ("compact", ("_scatter_gather_elementwise_kernel",)),
    ("copy", ("direct_copy_kernel", "Memcpy DtoD")),
    ("index", ("arange", "elementwise_kernel")),
    ("host_sync", ("Memcpy DtoH",)),
    ("comm", ("AllGather", "ncclDevKernel")),
    ("route_kernel", ("_sparse_ep_route_kernel",)),
    ("cat", ("CatArrayBatchedCopy",)),
)


def classify(kernel_name: str) -> str:
    """Return the category of a kernel template name."""
    for category, needles in _KERNEL_CATEGORIES:
        if any(needle in kernel_name for needle in needles):
            return category
    return "other"


class StubCommunicator:
    """Stand in for the NCCL communicator of a single process."""

    def all_gather(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        out.copy_(inp.expand_as(out))


class StubManager:
    """The attributes of the manager that the layout builder uses."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.rank = 0
        self.pynccl_comm = StubCommunicator()


def count_kernels(call, iters: int) -> collections.Counter:
    """Count the CUDA kernels of ``call`` per iteration."""
    for _ in range(3):
        call()
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            call()
        torch.cuda.synchronize()

    counter: collections.Counter = collections.Counter()
    for event in prof.key_averages():
        device_type = getattr(event, "device_type", None)
        if device_type is None or str(device_type) != "DeviceType.CUDA":
            continue
        counter[event.key] += event.count / iters
    return counter


def summarize(counter: collections.Counter) -> dict[str, Any]:
    """Group the kernel counts by category."""
    categories: collections.Counter = collections.Counter()
    for name, count in counter.items():
        categories[classify(name)] += count

    return {
        "total_kernels_per_call": sum(counter.values()),
        "categories": dict(sorted(categories.items())),
        "kernels": [
            {"name": name, "count": count} for name, count in counter.most_common()
        ],
    }


def git_revision() -> str | None:
    """Return the git revision of the working tree."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent.parent,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--tokens-per-rank", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--num-global-experts", type=int, default=256)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    if args.world_size < 1:
        parser.error("--world-size must be positive")
    if args.tokens_per_rank < 1:
        parser.error("--tokens-per-rank must be positive")
    if args.iters < 1:
        parser.error("--iters must be positive")
    if args.num_global_experts % args.world_size != 0:
        parser.error("--num-global-experts must be divisible by --world-size")
    if not torch.cuda.is_available():
        parser.error("a CUDA device is required")
    return args


def main() -> int:
    args = parse_args()

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)

    topk_ids = torch.randint(
        0,
        args.num_global_experts,
        (args.tokens_per_rank, args.top_k),
        dtype=torch.int32,
        device=device,
    )
    expert_owner = (
        torch.arange(args.num_global_experts, dtype=torch.int32, device=device)
        // (args.num_global_experts // args.world_size)
    ).clamp(max=args.world_size - 1)

    stub = StubManager(args.world_size)

    reference = count_kernels(
        lambda: Sm70SparseTokenAll2AllManager._build_layout(
            stub, topk_ids, expert_owner, args.tokens_per_rank
        ),
        args.iters,
    )
    fused = count_kernels(
        lambda: Sm70SparseTokenAll2AllManager._build_layout_fused(
            stub, topk_ids, expert_owner, args.tokens_per_rank
        ),
        args.iters,
    )

    result = {
        "schema_version": 1,
        "profile": "sm70_sparse_ep_kernel_attribution",
        "git_revision": git_revision(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "config": {
            "world_size": args.world_size,
            "tokens_per_rank": args.tokens_per_rank,
            "hidden_size": args.hidden_size,
            "top_k": args.top_k,
            "num_global_experts": args.num_global_experts,
            "iters": args.iters,
            "seed": args.seed,
        },
        "reference_layout": summarize(reference),
        "fused_layout": summarize(fused),
        "notes": (
            "The count exchange is a stub copy in this measurement, so it shows "
            "up in the copy category. In a real run it is one NCCL AllGather "
            "kernel, so the kernel count per call does not change. The layout "
            "runs on one GPU because it never touches the peer ranks."
        ),
    }

    output = Path(args.output_json)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    for label in ("reference_layout", "fused_layout"):
        summary = result[label]
        print(f"\n{label}: {summary['total_kernels_per_call']:.0f} kernels per call")
        for category, count in summary["categories"].items():
            print(f"  {count:5.1f}  {category}")

    saved = (
        result["reference_layout"]["total_kernels_per_call"]
        - result["fused_layout"]["total_kernels_per_call"]
    )
    print(f"\nthe fused layout removes {saved:.0f} kernels per dispatch round")
    print(
        "the count exchange is a stub copy here, it is one NCCL AllGather "
        "kernel in a real run"
    )
    print(f"results written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
