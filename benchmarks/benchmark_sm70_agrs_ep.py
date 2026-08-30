#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the AgRs MoE dispatch/combine reference path on one node.

The benchmark uses the production ``AgRsAll2AllManager`` and vLLM DP/EP
process groups. It compares balanced and skewed token placement while keeping
the total number of tokens constant:

* balanced(T): [T, T, T, T]
* skewed(T):   [3T, T, 0, 0]

Example:
    .venv/bin/python benchmarks/benchmark_sm70_agrs_ep.py \
        --world-size 4 --tokens-per-rank 1 4 16 \
        --hidden-size 2048 --top-k 8 --output-json agrs-baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.utils.network_utils import get_open_port


@dataclass(frozen=True)
class Case:
    pattern: str
    token_scale: int
    sizes: tuple[int, ...]

    @property
    def name(self) -> str:
        return f"{self.pattern}-t{self.token_scale}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument(
        "--tokens-per-rank",
        type=int,
        nargs="+",
        default=[1, 4, 16],
        help="Balanced tokens per rank; skewed uses [3T,T,0,0].",
    )
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    for name in ("world_size", "hidden_size", "top_k", "trials"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if any(tokens < 1 for tokens in args.tokens_per_rank):
        parser.error("--tokens-per-rank values must be positive")
    if args.world_size != 4:
        parser.error("phase-0 skewed placement currently requires --world-size 4")
    if torch.cuda.device_count() < args.world_size:
        parser.error(
            f"need {args.world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    return args


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_us(samples: list[float]) -> dict[str, float]:
    return {
        "mean_us": statistics.fmean(samples),
        "p50_us": percentile(samples, 0.50),
        "p90_us": percentile(samples, 0.90),
        "min_us": min(samples),
        "max_us": max(samples),
    }


def make_cases(tokens_per_rank: list[int]) -> list[Case]:
    cases = []
    for tokens in tokens_per_rank:
        cases.append(Case("balanced", tokens, (tokens, tokens, tokens, tokens)))
        cases.append(Case("skewed", tokens, (3 * tokens, tokens, 0, 0)))
    return cases


def init_dp_environment(
    rank: int,
    world_size: int,
    distributed_port: int,
    dp_port: int,
) -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.parallel import ParallelConfig
    from vllm.distributed.parallel_state import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    vllm_config = VllmConfig()
    vllm_config.parallel_config = ParallelConfig(
        data_parallel_size=world_size,
        data_parallel_rank=rank,
        _data_parallel_master_port_list=[dp_port],
    )
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://localhost:{distributed_port}",
            local_rank=rank,
        )
        ensure_model_parallel_initialized(1, 1)


def make_forward_context(rank: int, sizes: tuple[int, ...]):
    from vllm.config.parallel import ParallelConfig
    from vllm.config.vllm import VllmConfig
    from vllm.forward_context import set_forward_context

    class AttentionMetadataPlaceholder:
        dp_metadata = None

    vllm_config = VllmConfig()
    vllm_config.parallel_config = ParallelConfig(
        data_parallel_size=len(sizes),
        data_parallel_rank=rank,
        is_moe_model=True,
    )
    return set_forward_context(
        AttentionMetadataPlaceholder(),
        vllm_config,
        num_tokens=sizes[rank],
        num_tokens_across_dp=torch.tensor(sizes, dtype=torch.int),
    )


def time_cuda_call(callable_: Any, warmup: bool) -> tuple[float | None, int]:
    dist.barrier()
    host_start_ns = time.perf_counter_ns()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    callable_()
    end.record()
    end.synchronize()
    if warmup:
        return None, host_start_ns
    return start.elapsed_time(end) * 1000.0, host_start_ns


def validate_dispatch(
    dispatched: torch.Tensor,
    sizes: tuple[int, ...],
    hidden_size: int,
) -> None:
    assert dispatched.shape == (sum(sizes), hidden_size)
    offset = 0
    for source_rank, size in enumerate(sizes):
        expected = torch.full(
            (size, hidden_size),
            float(source_rank + 1),
            device=dispatched.device,
            dtype=dispatched.dtype,
        )
        torch.testing.assert_close(dispatched[offset : offset + size], expected)
        offset += size


def run_case(
    rank: int,
    case: Case,
    hidden_size: int,
    top_k: int,
    warmup: int,
    trials: int,
) -> dict[str, Any]:
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from vllm.forward_context import get_forward_context

    device = torch.device(f"cuda:{rank}")
    local_tokens = case.sizes[rank]
    total_tokens = sum(case.sizes)
    hidden = torch.full(
        (local_tokens, hidden_size),
        float(rank + 1),
        device=device,
        dtype=torch.float16,
    )
    topk_weights = torch.full(
        (local_tokens, top_k),
        1.0 / top_k,
        device=device,
        dtype=torch.float32,
    )
    topk_ids = (
        torch.arange(top_k, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(local_tokens, top_k)
        .contiguous()
    )
    expert_output = torch.full(
        (total_tokens, hidden_size),
        float(rank + 1),
        device=device,
        dtype=torch.float16,
    )

    with make_forward_context(rank, case.sizes):
        manager = AgRsAll2AllManager(get_ep_group().cpu_group)
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None

        with dp_metadata.sp_local_sizes(sequence_parallel_size=1):
            dispatched, dispatched_weights, dispatched_ids = manager.dispatch(
                hidden,
                topk_weights,
                topk_ids,
                is_sequence_parallel=True,
            )
            validate_dispatch(dispatched, case.sizes, hidden_size)
            assert dispatched_weights.shape == (total_tokens, top_k)
            assert dispatched_ids.shape == (total_tokens, top_k)

            combined = manager.combine(
                expert_output,
                is_sequence_parallel=True,
            )
            assert combined.shape == (local_tokens, hidden_size)
            torch.testing.assert_close(
                combined,
                torch.full_like(
                    combined,
                    float(sum(range(1, len(case.sizes) + 1))),
                ),
            )

            def dispatch() -> None:
                manager.dispatch(
                    hidden,
                    topk_weights,
                    topk_ids,
                    is_sequence_parallel=True,
                )

            def combine() -> None:
                manager.combine(
                    expert_output,
                    is_sequence_parallel=True,
                )

            for _ in range(warmup):
                time_cuda_call(dispatch, warmup=True)
                time_cuda_call(combine, warmup=True)

            dispatch_us = []
            dispatch_host_start_ns = []
            combine_us = []
            combine_host_start_ns = []
            for _ in range(trials):
                elapsed_us, host_start_ns = time_cuda_call(dispatch, warmup=False)
                assert elapsed_us is not None
                dispatch_us.append(elapsed_us)
                dispatch_host_start_ns.append(host_start_ns)

                elapsed_us, host_start_ns = time_cuda_call(combine, warmup=False)
                assert elapsed_us is not None
                combine_us.append(elapsed_us)
                combine_host_start_ns.append(host_start_ns)

        manager.destroy()

    return {
        "case": case.name,
        "rank": rank,
        "local_tokens": local_tokens,
        "dispatch": {
            **summarize_us(dispatch_us),
            "samples_us": dispatch_us,
            "host_start_ns": dispatch_host_start_ns,
        },
        "combine": {
            **summarize_us(combine_us),
            "samples_us": combine_us,
            "host_start_ns": combine_host_start_ns,
        },
    }


def worker(
    rank: int,
    args: argparse.Namespace,
    distributed_port: int,
    dp_port: int,
    result_queue: Queue,
) -> None:
    try:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        torch.accelerator.set_device_index(rank)
        torch.manual_seed(args.seed)
        init_dp_environment(rank, args.world_size, distributed_port, dp_port)
        cases = make_cases(args.tokens_per_rank)
        results = [
            run_case(
                rank,
                case,
                args.hidden_size,
                args.top_k,
                args.warmup,
                args.trials,
            )
            for case in cases
        ]
        dist.barrier()
        result_queue.put({"rank": rank, "results": results})
    except Exception:
        result_queue.put({"rank": rank, "error": traceback.format_exc()})
        sys.exit(1)
    finally:
        if dist.is_initialized():
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()


def git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def logical_payload_bytes(
    case: Case,
    world_size: int,
    hidden_size: int,
    top_k: int,
) -> dict[str, int]:
    total_tokens = sum(case.sizes)
    hidden_bytes = total_tokens * hidden_size * torch.float16.itemsize
    weights_bytes = total_tokens * top_k * torch.float32.itemsize
    ids_bytes = total_tokens * top_k * torch.int32.itemsize
    dispatch = (world_size - 1) * (hidden_bytes + weights_bytes + ids_bytes)
    combine = (world_size - 1) * hidden_bytes
    return {
        "dispatch_logical_bytes": dispatch,
        "combine_logical_bytes": combine,
        "total_logical_bytes": dispatch + combine,
    }


def aggregate(
    args: argparse.Namespace,
    rank_payloads: list[dict[str, Any]],
) -> dict[str, Any]:
    cases = make_cases(args.tokens_per_rank)
    by_rank = {payload["rank"]: payload["results"] for payload in rank_payloads}
    aggregate_cases = []
    for case_index, case in enumerate(cases):
        rank_results = [by_rank[rank][case_index] for rank in range(args.world_size)]
        dispatch_skew_us = [
            (max(starts) - min(starts)) / 1000.0
            for starts in zip(
                *(result["dispatch"]["host_start_ns"] for result in rank_results),
                strict=True,
            )
        ]
        combine_skew_us = [
            (max(starts) - min(starts)) / 1000.0
            for starts in zip(
                *(result["combine"]["host_start_ns"] for result in rank_results),
                strict=True,
            )
        ]
        aggregate_cases.append(
            {
                "case": case.name,
                "pattern": case.pattern,
                "token_scale": case.token_scale,
                "tokens_per_rank": list(case.sizes),
                "total_tokens": sum(case.sizes),
                **logical_payload_bytes(
                    case,
                    args.world_size,
                    args.hidden_size,
                    args.top_k,
                ),
                "dispatch_host_call_skew": {
                    **summarize_us(dispatch_skew_us),
                    "samples_us": dispatch_skew_us,
                },
                "combine_host_call_skew": {
                    **summarize_us(combine_skew_us),
                    "samples_us": combine_skew_us,
                },
                "ranks": rank_results,
            }
        )

    return {
        "schema_version": 1,
        "benchmark": "sm70_agrs_ep",
        "git_revision": git_revision(),
        "world_size": args.world_size,
        "hidden_size": args.hidden_size,
        "top_k": args.top_k,
        "hidden_dtype": "float16",
        "topk_weight_dtype": "float32",
        "topk_id_dtype": "int32",
        "warmup": args.warmup,
        "trials": args.trials,
        "seed": args.seed,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_names": [
            torch.cuda.get_device_name(index) for index in range(args.world_size)
        ],
        "payload_accounting": (
            "Logical inter-rank payload implied by tensor shapes and dtypes; "
            "not physical NVLink bytes or NCCL protocol overhead."
        ),
        "cases": aggregate_cases,
    }


def main() -> int:
    args = parse_args()
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method("spawn")

    distributed_port = get_open_port()
    dp_port = get_open_port()
    result_queue = mp.Queue()
    processes = [
        mp.Process(
            target=worker,
            args=(rank, args, distributed_port, dp_port, result_queue),
        )
        for rank in range(args.world_size)
    ]
    for process in processes:
        process.start()

    rank_payloads = [result_queue.get() for _ in processes]
    for process in processes:
        process.join()
    result_queue.close()
    result_queue.join_thread()

    errors = [
        payload for payload in rank_payloads if "error" in payload
    ]
    failed = [process for process in processes if process.exitcode != 0]
    if errors or failed:
        for payload in errors:
            print(
                f"Rank {payload['rank']} failed:\n{payload['error']}",
                file=sys.stderr,
            )
        return 1

    output = aggregate(
        args,
        sorted(rank_payloads, key=lambda payload: payload["rank"]),
    )
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for case in output["cases"]:
        dispatch_p50 = max(
            rank["dispatch"]["p50_us"] for rank in case["ranks"]
        )
        combine_p50 = max(rank["combine"]["p50_us"] for rank in case["ranks"])
        print(
            f"{case['case']}: dispatch max-rank p50={dispatch_p50:.2f} us, "
            f"combine max-rank p50={combine_p50:.2f} us, "
            f"logical payload={case['total_logical_bytes']} bytes"
        )
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
