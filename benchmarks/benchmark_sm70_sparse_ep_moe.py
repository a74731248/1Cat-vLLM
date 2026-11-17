#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the SM70 sparse expert parallel dispatch/combine backend.

The benchmark runs the ``allgather_reducescatter`` (AgRs) backend and the
``sm70_sparse_ep`` backend in the same process and compares them:

* the latency of the dispatch and of the combine call,
* the latency of a full dispatch/combine round,
* the logical payload that crosses the interconnect,
* the agreement of the two results.

The methodology (shapes, warmup, trials, percentile function) follows
``benchmarks/benchmark_sm70_agrs_ep.py`` so that the results can be compared
with the phase-0 AgRs baseline. Unlike the AgRs baseline, the routing is
random but deterministic, because the payload of the sparse backend depends
on the routing.

Example:
    .venv/bin/python benchmarks/benchmark_sm70_sparse_ep_moe.py \
        --world-size 4 --tokens-per-rank 1 4 16 \
        --hidden-size 2048 --top-k 8 \
        --output-json sm70-sparse-ep.json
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
    top_k: int = 8
    routing: str = "random"

    @property
    def name(self) -> str:
        return f"{self.pattern}-t{self.token_scale}-k{self.top_k}-{self.routing}"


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
    parser.add_argument(
        "--top-ks",
        type=int,
        nargs="+",
        default=None,
        help="Sweep the number of experts per token; defaults to --top-k.",
    )
    parser.add_argument(
        "--routings",
        nargs="+",
        default=["random"],
        choices=["random", "local", "spread"],
        help=(
            "random: uniform top-k over all experts; "
            "local: every token picks one rank (best case); "
            "spread: the top-k experts are spread over the ranks."
        ),
    )
    parser.add_argument("--experts-per-rank", type=int, default=8)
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


def make_cases(
    tokens_per_rank: list[int],
    world_size: int,
    top_ks: list[int],
    routings: list[str],
) -> list[Case]:
    cases = []
    for top_k in top_ks:
        for routing in routings:
            for tokens in tokens_per_rank:
                sizes = [tokens] * world_size
                cases.append(Case("balanced", tokens, tuple(sizes), top_k, routing))
                skewed = [3 * tokens, tokens] + [0] * (world_size - 2)
                cases.append(Case("skewed", tokens, tuple(skewed), top_k, routing))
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


def make_batch(
    rank: int,
    local_tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    seed: int,
    routing: str,
    world_size: int,
    experts_per_rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a deterministic batch with a reproducible routing."""
    generator = torch.Generator(device="cpu").manual_seed(seed + rank)
    hidden = torch.randn(
        local_tokens, hidden_size, generator=generator, dtype=torch.float32
    ).to(device=device, dtype=torch.float16)
    raw_weights = torch.randn(
        local_tokens, top_k, generator=generator, dtype=torch.float32
    ).to(device)
    weights = torch.softmax(raw_weights, dim=-1).to(torch.float32).contiguous()

    if routing == "random":
        logits = torch.randn(
            local_tokens, num_experts, generator=generator, dtype=torch.float32
        ).to(device)
        _, ids = torch.topk(logits, top_k, dim=-1)
    elif routing == "local":
        # Every token is routed to a single rank: the best case for a sparse
        # dispatch, the hidden state is sent to one peer only.
        assert top_k <= experts_per_rank, (
            "the local routing needs top-k <= experts per rank"
        )
        target = torch.randint(
            0, world_size, (local_tokens,), generator=generator, dtype=torch.int64
        ).to(device)
        base = target * experts_per_rank
        ids = (
            base[:, None]
            + torch.arange(top_k, device=device, dtype=torch.int64)[None, :]
        )
    elif routing == "spread":
        # The top-k experts are spread over the ranks: the worst case for a
        # sparse dispatch, the hidden state reaches every rank.
        ranks = torch.arange(top_k, device=device, dtype=torch.int64) % world_size
        offset = torch.randint(
            0,
            experts_per_rank,
            (local_tokens, top_k),
            generator=generator,
            dtype=torch.int64,
        ).to(device)
        ids = ranks[None, :] * experts_per_rank + offset
    else:
        raise ValueError(f"unknown routing {routing!r}")

    return hidden, weights, ids.to(torch.int32).contiguous()


def expert_partial(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_owner: torch.Tensor,
    my_rank: int,
) -> torch.Tensor:
    """Stand-in for the local expert GEMM.

    Every rank computes the weighted sum of the slots of the experts that it
    owns, exactly like the local MoE kernels do. The result is the partial
    output of the rank for every row that it processed.
    """
    owner = expert_owner.to(topk_ids.device)[topk_ids.to(torch.int64)]
    is_local = owner == my_rank
    scale = (topk_ids.to(torch.float32) + 1.0) * is_local.to(torch.float32)
    weights = topk_weights.to(torch.float32) * scale
    return (weights.sum(dim=-1, keepdim=True) * hidden.to(torch.float32)).to(
        torch.float16
    )


def measure_agrs(
    manager,
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_owner: torch.Tensor,
    rank: int,
    warmup: int,
    trials: int,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Measure the AgRs dispatch and combine calls."""
    gathered = manager.dispatch(
        hidden, topk_weights, topk_ids, is_sequence_parallel=True
    )

    def dispatch() -> None:
        manager.dispatch(hidden, topk_weights, topk_ids, is_sequence_parallel=True)

    def combine() -> None:
        manager.combine(partial, is_sequence_parallel=True)

    partial = expert_partial(*gathered, expert_owner, rank)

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

    output = manager.combine(partial, is_sequence_parallel=True)
    return (
        {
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
        },
        output,
    )


def measure_sparse(
    manager,
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_owner: torch.Tensor,
    rank: int,
    warmup: int,
    trials: int,
) -> tuple[dict[str, Any], torch.Tensor, dict[str, int]]:
    """Measure the sparse dispatch and combine calls."""
    result = manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)
    partial = expert_partial(
        result.hidden_states, result.topk_weights, result.topk_ids, expert_owner, rank
    )

    def dispatch() -> None:
        manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)

    def combine() -> None:
        manager.combine_sparse(result, partial)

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

    # The byte counters are cumulative, so one clean round is measured
    # separately to report the payload of a single dispatch/combine round.
    manager.metrics.reset()
    clean_result = manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)
    manager.combine_sparse(clean_result, partial)
    metrics = manager.metrics
    bytes_sent = {
        "dispatch_bytes_sent": metrics.dispatch_bytes_sent,
        "combine_bytes_sent": metrics.combine_bytes_sent,
        "count_exchange_bytes": metrics.count_exchange_bytes,
        "total_bytes_sent": (
            metrics.dispatch_bytes_sent
            + metrics.combine_bytes_sent
            + metrics.count_exchange_bytes
        ),
        "dispatched_pairs": metrics.dispatched_pairs,
        "local_pairs": metrics.local_pairs,
    }
    output = manager.combine_sparse(result, partial)
    return (
        {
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
        },
        output,
        bytes_sent,
    )


def run_case(
    rank: int,
    world_size: int,
    case: Case,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import (
        AgRsAll2AllManager,
        Sm70SparseTokenAll2AllManager,
    )
    from vllm.forward_context import get_forward_context

    device = torch.device(f"cuda:{rank}")
    local_tokens = case.sizes[rank]
    num_experts = world_size * args.experts_per_rank

    hidden, topk_weights, topk_ids = make_batch(
        rank,
        local_tokens,
        args.hidden_size,
        num_experts,
        case.top_k,
        device,
        args.seed,
        case.routing,
        world_size,
        args.experts_per_rank,
    )

    ep_group = get_ep_group()
    communicator = ep_group.device_communicator
    sparse_manager = Sm70SparseTokenAll2AllManager(
        ep_group.cpu_group,
        pynccl_comm=communicator.pynccl_comm,
    )
    if not sparse_manager.supports_sparse_dispatch:
        raise RuntimeError(
            f"the sparse backend is unavailable: {sparse_manager.unsupported_reason}"
        )
    expert_owner = sparse_manager.get_expert_owner_map(
        num_global_experts=num_experts,
        placement_strategy="linear",
    )

    agrs_manager = AgRsAll2AllManager(ep_group.cpu_group)
    with make_forward_context(rank, case.sizes):
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        with dp_metadata.sp_local_sizes(sequence_parallel_size=1):
            agrs_result, agrs_output = measure_agrs(
                agrs_manager,
                hidden,
                topk_weights,
                topk_ids,
                expert_owner,
                rank,
                args.warmup,
                args.trials,
            )

    sparse_result, sparse_output, bytes_sent = measure_sparse(
        sparse_manager,
        hidden,
        topk_weights,
        topk_ids,
        expert_owner,
        rank,
        args.warmup,
        args.trials,
    )

    torch.testing.assert_close(
        sparse_output.to(torch.float32),
        agrs_output.to(torch.float32),
        rtol=2e-2,
        atol=2e-2,
    )

    agrs_manager.destroy()
    return {
        "case": case.name,
        "rank": rank,
        "local_tokens": local_tokens,
        "agrs": agrs_result,
        "sparse": sparse_result,
        "sparse_bytes_sent": bytes_sent,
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
        cases = make_cases(
            args.tokens_per_rank,
            args.world_size,
            args.top_ks,
            args.routings,
        )
        results = [run_case(rank, args.world_size, case, args) for case in cases]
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


def agrs_logical_payload_bytes(
    case: Case,
    world_size: int,
    hidden_size: int,
    top_k: int,
) -> dict[str, int]:
    """Logical payload of the AgRs backend, same model as the phase-0 doc."""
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
    cases = make_cases(
        args.tokens_per_rank,
        args.world_size,
        args.top_ks,
        args.routings,
    )
    by_rank = {payload["rank"]: payload["results"] for payload in rank_payloads}
    aggregate_cases = []
    for case_index, case in enumerate(cases):
        rank_results = [by_rank[rank][case_index] for rank in range(args.world_size)]
        agrs_bytes = agrs_logical_payload_bytes(
            case, args.world_size, args.hidden_size, case.top_k
        )
        sparse_bytes = {
            key: sum(result["sparse_bytes_sent"][key] for result in rank_results)
            for key in rank_results[0]["sparse_bytes_sent"]
        }
        sparse_bytes["total_logical_bytes"] = sparse_bytes["total_bytes_sent"]
        agrs_p50 = max(
            result["agrs"]["dispatch"]["p50_us"] + result["agrs"]["combine"]["p50_us"]
            for result in rank_results
        )
        sparse_p50 = max(
            result["sparse"]["dispatch"]["p50_us"]
            + result["sparse"]["combine"]["p50_us"]
            for result in rank_results
        )
        aggregate_cases.append(
            {
                "case": case.name,
                "pattern": case.pattern,
                "token_scale": case.token_scale,
                "tokens_per_rank": list(case.sizes),
                "total_tokens": sum(case.sizes),
                **agrs_bytes,
                "sparse_bytes": sparse_bytes,
                "byte_reduction": (
                    1.0
                    - sparse_bytes["total_logical_bytes"]
                    / agrs_bytes["total_logical_bytes"]
                ),
                "max_rank_agrs_dispatch_combine_p50_us": agrs_p50,
                "max_rank_sparse_dispatch_combine_p50_us": sparse_p50,
                "latency_reduction": 1.0 - sparse_p50 / agrs_p50,
                "ranks": rank_results,
            }
        )

    return {
        "schema_version": 1,
        "benchmark": "sm70_sparse_ep_moe",
        "git_revision": git_revision(),
        "world_size": args.world_size,
        "hidden_size": args.hidden_size,
        "top_ks": args.top_ks,
        "routings": args.routings,
        "experts_per_rank": args.experts_per_rank,
        "num_global_experts": args.world_size * args.experts_per_rank,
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
        "routing": "deterministic random top-k over the global experts",
        "payload_accounting": (
            "Logical inter-rank payload implied by tensor shapes and dtypes; "
            "not physical NVLink bytes or NCCL protocol overhead. The AgRs "
            "numbers use the same model as the phase-0 baseline, the sparse "
            "numbers are counted by the backend itself."
        ),
        "cases": aggregate_cases,
    }


def main() -> int:
    args = parse_args()
    if args.top_ks is None:
        args.top_ks = [args.top_k]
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

    errors = [payload for payload in rank_payloads if "error" in payload]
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
        print(
            f"{case['case']}: "
            f"AgRs max-rank dispatch+combine p50="
            f"{case['max_rank_agrs_dispatch_combine_p50_us']:.2f} us, "
            f"sparse max-rank dispatch+combine p50="
            f"{case['max_rank_sparse_dispatch_combine_p50_us']:.2f} us, "
            f"latency reduction={case['latency_reduction'] * 100:.1f} %, "
            f"payload {case['total_logical_bytes']} -> "
            f"{case['sparse_bytes']['total_logical_bytes']} bytes "
            f"({case['byte_reduction'] * 100:.1f} % reduction)"
        )
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
