#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Profile the SM70 sparse expert parallel dispatch/combine against AgRs.

The benchmark ``benchmark_sm70_sparse_ep_moe.py`` shows that the sparse
backend moves fewer bytes than the ``allgather_reducescatter`` (AgRs)
backend but is much slower. This script answers *why* by running four
controlled experiments on the same topology:

E1  latency and kernel level comparison of the two backends,
E2  stage attribution inside the sparse dispatch/combine and inside the
    AgRs dispatch/combine,
E3  the cost of the host round trip that the sparse path performs,
E4  an ablation of the sparse path without the host round trip, compared
    against the NCCL collectives of the AgRs path.

Every experiment runs on the same GPUs with the same routing, so the
numbers can be compared directly.

Example:
    .venv/bin/python benchmarks/profile_sm70_sparse_ep.py \
        --world-size 4 --tokens-per-rank 1 4 16 64 \
        --hidden-size 2048 --top-k 8 --num-global-experts 256 \
        --routings random --output-json sm70-sparse-ep-profile.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_sm70_sparse_ep_moe import (  # noqa: E402
    expert_partial,
    init_dp_environment,
    make_batch,
    make_forward_context,
    summarize_us,
)


@dataclass(frozen=True)
class ProfileCase:
    """One (token count, routing) combination that is profiled."""

    tokens_per_rank: int
    routing: str
    top_k: int

    @property
    def name(self) -> str:
        return f"t{self.tokens_per_rank}-k{self.top_k}-{self.routing}"


@dataclass
class StageTimer:
    """Accumulate the wall clock time that the CPU spends in a stage."""

    stages: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def wrap(self, name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter_ns()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = (time.perf_counter_ns() - start) / 1000.0
                self.stages[name] = self.stages.get(name, 0.0) + elapsed
                self.counts[name] = self.counts.get(name, 0) + 1

        return wrapper

    def report(self, calls: int) -> dict[str, dict[str, float]]:
        return {
            name: {
                "cpu_us_per_call": self.stages[name] / max(calls, 1),
                "calls_per_call": self.counts[name] / max(calls, 1),
            }
            for name in self.stages
        }

    def reset(self) -> None:
        self.stages.clear()
        self.counts.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument(
        "--tokens-per-rank",
        type=int,
        nargs="+",
        default=[1, 4, 16, 64],
    )
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--num-global-experts",
        type=int,
        default=256,
        help="Global expert count, the AWQ model of the target uses 256.",
    )
    parser.add_argument(
        "--routings",
        nargs="+",
        default=["random"],
        choices=["random", "local", "spread"],
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--ramp-iters",
        type=int,
        default=100,
        help="Iterations that run before the measurement to ramp the clocks.",
    )
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--profile-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    if args.world_size < 1:
        parser.error("--world-size must be positive")
    if args.profile_iters < 1:
        parser.error("--profile-iters must be positive")
    if args.num_global_experts % args.world_size != 0:
        parser.error("--num-global-experts must be divisible by --world-size")
    if any(tokens < 1 for tokens in args.tokens_per_rank):
        parser.error("--tokens-per-rank values must be positive")
    if torch.cuda.device_count() < args.world_size:
        parser.error(
            f"need {args.world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    return args


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------


def measure_call(
    call: Callable[[], Any],
    warmup: int,
    trials: int,
    timer: StageTimer | None = None,
) -> dict[str, Any]:
    """Measure the host side and the wall clock latency of a call.

    ``host`` is the time that the CPU spends inside the call. For the sparse
    backend the call blocks on a device to host copy, so it contains the
    stall of that synchronization.
    ``round`` is the time until the GPU work of the call has finished, which
    is the latency that a serving loop observes.
    """
    for _ in range(warmup):
        call()
    if timer is not None:
        timer.reset()
    torch.cuda.synchronize()

    host_us: list[float] = []
    round_us: list[float] = []
    for _ in range(trials):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        call()
        host_us.append((time.perf_counter_ns() - start) / 1000.0)
        torch.cuda.synchronize()
        round_us.append((time.perf_counter_ns() - start) / 1000.0)

    result = {
        "host": summarize_us(host_us),
        "round": summarize_us(round_us),
        "host_samples_us": host_us,
        "round_samples_us": round_us,
    }
    if timer is not None:
        result["stages"] = timer.report(trials)
    return result


def measure_launch_overhead(device: torch.device, iters: int = 500) -> dict[str, float]:
    """Measure the CPU cost of one CUDA kernel launch on this machine.

    The sparse backend issues many small kernels per dispatch round, the
    AgRs backend issues one collective kernel. The launch overhead is
    therefore the unit in which the two backends have to be compared.
    """
    scratch = torch.zeros(1, device=device)
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(iters):
        scratch.add_(1.0)
    launch_us = (time.perf_counter_ns() - start) / 1000.0 / iters
    torch.cuda.synchronize()
    return {"launch_us": launch_us, "iters": iters}


def measure_pipelined(
    call: Callable[[], Any],
    warmup: int,
    iters: int,
) -> dict[str, float]:
    """Measure the steady state cost of a call that is issued back to back.

    The isolated latency of a dispatch round exposes the whole CPU launch
    cost of the round, because the GPU is idle while the CPU prepares the
    next round. A serving loop issues the rounds of the different layers
    back to back, so the amortized cost per round is the number that
    decides the throughput.
    """
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter_ns()
    for _ in range(iters):
        call()
    torch.cuda.synchronize()
    total_us = (time.perf_counter_ns() - start) / 1000.0
    return {"per_round_us": total_us / iters, "iters": iters}


def summarize_profiler(prof: Any, iters: int) -> dict[str, Any]:
    """Aggregate a torch profiler trace into per kernel statistics.

    Only the entries whose device type is CUDA are counted, the CPU
    operations would count the device time of their children a second time.
    """
    kernels: dict[str, dict[str, float]] = {}
    device_us = 0.0
    kernel_count = 0
    nccl_us = 0.0
    nccl_count = 0
    memcpy_us = 0.0
    memcpy_count = 0

    for event in prof.key_averages():
        if getattr(event, "device_type", None) != DeviceType.CUDA:
            continue
        self_device_us = float(getattr(event, "self_device_time_total", 0.0) or 0.0)
        count = int(event.count)
        if self_device_us <= 0.0:
            continue
        entry = kernels.setdefault(event.key, {"count": 0, "us": 0.0})
        entry["count"] += count
        entry["us"] += self_device_us
        device_us += self_device_us
        kernel_count += count
        lowered = event.key.lower()
        if "nccl" in lowered:
            nccl_us += self_device_us
            nccl_count += count
        elif "memcpy" in lowered or "memset" in lowered:
            memcpy_us += self_device_us
            memcpy_count += count

    top_kernels = sorted(kernels.items(), key=lambda item: -item[1]["us"])[:12]
    return {
        "iters": iters,
        "device_us_per_iter": device_us / iters,
        "kernel_count_per_iter": kernel_count / iters,
        "nccl_us_per_iter": nccl_us / iters,
        "nccl_count_per_iter": nccl_count / iters,
        "memcpy_us_per_iter": memcpy_us / iters,
        "memcpy_count_per_iter": memcpy_count / iters,
        "top_kernels": [
            {
                "name": name,
                "count_per_iter": stats["count"] / iters,
                "us_per_iter": stats["us"] / iters,
            }
            for name, stats in top_kernels
        ],
    }


def run_profiler(call: Callable[[], Any], iters: int) -> dict[str, Any]:
    """Profile ``iters`` calls of ``call`` and return the summary."""
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
    ) as prof:
        for _ in range(iters):
            call()
        torch.cuda.synchronize()
    return summarize_profiler(prof, iters)


def measure_host_roundtrip(
    pynccl_comm: Any,
    world_size: int,
    device: torch.device,
    trials: int,
) -> dict[str, Any]:
    """Measure the host round trip that the sparse path performs.

    The sparse dispatch exchanges the per peer pair counts with a small
    all-gather and then copies the result to the host to size the send and
    receive buffers. This measures the cost of that copy, with and without
    the all-gather in front of it.
    """
    counts = torch.empty(world_size, world_size, dtype=torch.int32, device=device)
    pair_counts = torch.zeros(world_size, dtype=torch.int32, device=device)

    def exchange() -> None:
        pynccl_comm.all_gather(counts, pair_counts)

    def exchange_and_copy() -> None:
        pynccl_comm.all_gather(counts, pair_counts)
        host_info = counts.reshape(-1).cpu()
        assert host_info.numel() == world_size * world_size

    def copy_only() -> None:
        host_info = counts.reshape(-1).cpu()
        assert host_info.numel() == world_size * world_size

    raw = {
        "allgather_only": measure_call(exchange, warmup=10, trials=trials),
        "allgather_and_d2h": measure_call(exchange_and_copy, warmup=10, trials=trials),
        "d2h_only": measure_call(copy_only, warmup=10, trials=trials),
    }
    return {
        key: {
            "host_p50_us": value["host"]["p50_us"],
            "round_p50_us": value["round"]["p50_us"],
        }
        for key, value in raw.items()
    }


# ---------------------------------------------------------------------------
# E4: ablation of the sparse path without the host round trip
# ---------------------------------------------------------------------------


def fixed_capacity_dispatch(
    pynccl_comm: Any,
    group: Any,
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_owner: torch.Tensor,
    rank: int,
    world_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Dispatch with a fixed per peer capacity, without any host round trip.

    A token contributes at most one pair to a given peer, so the capacity of
    one peer to peer transfer is the number of local tokens. With that
    capacity fixed, the shape of every send and receive buffer is known on
    the host and the count exchange and the device to host copy can be
    dropped. The unused slots of the buffers stay zero, so the payload that
    crosses the interconnect is the worst case of the sparse dispatch.

    This is an upper bound for any design that avoids the host round trip:
    it moves at most as many bytes as the variable size dispatch and it
    needs no synchronization at all.
    """
    num_tokens, hidden_size = hidden.shape
    top_k = topk_ids.shape[1]
    capacity = num_tokens

    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    dest = expert_owner.to(torch.int64).index_select(0, flat_ids)
    token = torch.arange(num_tokens, device=device, dtype=torch.int64)
    token = token.repeat_interleave(top_k)
    key = dest * (num_tokens + 1) + token
    sorted_key, sort_index = torch.sort(key)
    sorted_dest = dest.index_select(0, sort_index)
    sorted_token = token.index_select(0, sort_index)
    is_new = torch.ones_like(sorted_key, dtype=torch.bool)
    is_new[1:] = sorted_key[1:] != sorted_key[:-1]
    is_remote = is_new & (sorted_dest != rank)

    peers = [peer for peer in range(world_size) if peer != rank]
    slot = torch.zeros_like(sorted_dest)
    for peer in peers:
        in_peer = is_remote & (sorted_dest == peer)
        position = torch.cumsum(in_peer.to(torch.int64), dim=0) - 1
        slot = torch.where(in_peer, position, slot)

    send_index = torch.zeros(world_size, capacity, dtype=torch.int64, device=device)
    for peer in peers:
        in_peer = is_remote & (sorted_dest == peer)
        send_index[peer, slot[in_peer]] = sorted_token[in_peer]

    send_hidden = torch.zeros(
        world_size, capacity, hidden_size, dtype=hidden.dtype, device=device
    )
    recv_hidden = torch.zeros_like(send_hidden)
    for peer in peers:
        send_hidden[peer] = hidden.index_select(0, send_index[peer])

    ops = []
    for peer in peers:
        ops.append(
            torch.distributed.P2POp(
                torch.distributed.isend,
                send_hidden[peer],
                group=group,
                group_peer=peer,
            )
        )
        ops.append(
            torch.distributed.P2POp(
                torch.distributed.irecv,
                recv_hidden[peer],
                group=group,
                group_peer=peer,
            )
        )
    pynccl_comm.batch_isend_irecv(ops)

    return {
        "send_hidden": send_hidden,
        "recv_hidden": recv_hidden,
        "send_index": send_index,
    }


def fixed_capacity_combine(
    pynccl_comm: Any,
    group: Any,
    state: dict[str, torch.Tensor],
    partial: torch.Tensor,
    rank: int,
    world_size: int,
    num_tokens: int,
) -> torch.Tensor:
    """Combine the fixed capacity dispatch with a fixed capacity return path."""
    device = partial.device
    hidden_size = partial.shape[1]
    peers = [peer for peer in range(world_size) if peer != rank]

    back = torch.zeros(
        world_size, num_tokens, hidden_size, dtype=partial.dtype, device=device
    )
    recv_back = torch.zeros_like(back)
    ops = []
    for peer in peers:
        ops.append(
            torch.distributed.P2POp(
                torch.distributed.isend, back[peer], group=group, group_peer=peer
            )
        )
        ops.append(
            torch.distributed.P2POp(
                torch.distributed.irecv, recv_back[peer], group=group, group_peer=peer
            )
        )
    pynccl_comm.batch_isend_irecv(ops)

    output = torch.zeros(num_tokens, hidden_size, dtype=torch.float32, device=device)
    for peer in peers:
        source = state["send_index"][peer]
        output.index_add_(0, source, recv_back[peer].to(torch.float32))
    return output.to(partial.dtype)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def instrument_sparse_manager(manager: Any, timers: list[StageTimer]) -> None:
    """Wrap the internals of the sparse manager with stage timers.

    The wrappers only measure the time, they do not change the behaviour of
    the backend. The same wrapper feeds several timers, so that the
    reference layout and the fused layout can be measured with one
    instrumented manager.
    """

    def wrap(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        for timer in timers:
            function = timer.wrap(name, function)
        return function

    manager._build_layout = wrap("sparse::build_layout", manager._build_layout)
    manager._build_layout_fused = wrap(
        "sparse::build_layout_fused", manager._build_layout_fused
    )
    manager._pack_meta = wrap("sparse::pack_meta", manager._pack_meta)
    manager._unpack_meta = wrap("sparse::unpack_meta", manager._unpack_meta)
    pynccl_comm = manager.pynccl_comm
    pynccl_comm.all_gather = wrap("sparse::count_allgather", pynccl_comm.all_gather)
    pynccl_comm.batch_isend_irecv = wrap("sparse::p2p", pynccl_comm.batch_isend_irecv)


def instrument_agrs(communicator: Any, timer: StageTimer) -> None:
    """Wrap the collectives of the AgRs backend with stage timers."""
    communicator.all_gatherv = timer.wrap("agrs::all_gatherv", communicator.all_gatherv)
    communicator.reduce_scatterv = timer.wrap(
        "agrs::reduce_scatterv", communicator.reduce_scatterv
    )


@contextlib.contextmanager
def instrument_d2h(timers: list[StageTimer]):
    """Measure the device to host copies of the sparse path.

    The sparse dispatch copies the exchanged peer counts to the host to
    size the send and receive buffers. That copy blocks the CPU until the
    GPU has finished the count exchange.
    """
    original_cpu = torch.Tensor.cpu

    def cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter_ns()
        try:
            return original_cpu(self, *args, **kwargs)
        finally:
            elapsed = (time.perf_counter_ns() - start) / 1000.0
            for timer in timers:
                timer.stages["sparse::d2h"] = (
                    timer.stages.get("sparse::d2h", 0.0) + elapsed
                )
                timer.counts["sparse::d2h"] = timer.counts.get("sparse::d2h", 0) + 1

    torch.Tensor.cpu = cpu
    try:
        yield
    finally:
        torch.Tensor.cpu = original_cpu


def run_case(
    rank: int,
    world_size: int,
    case: ProfileCase,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import (
        AgRsAll2AllManager,
        Sm70SparseTokenAll2AllManager,
    )
    from vllm.forward_context import get_forward_context

    device = torch.device(f"cuda:{rank}")
    local_tokens = case.tokens_per_rank
    num_experts = args.num_global_experts
    experts_per_rank = num_experts // world_size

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
        experts_per_rank,
    )

    ep_group = get_ep_group()
    communicator = ep_group.device_communicator
    pynccl_comm = communicator.pynccl_comm
    cpu_group = ep_group.cpu_group
    sparse_manager = Sm70SparseTokenAll2AllManager(
        cpu_group,
        pynccl_comm=pynccl_comm,
    )
    if not sparse_manager.supports_sparse_dispatch:
        raise RuntimeError(
            f"the sparse backend is unavailable: {sparse_manager.unsupported_reason}"
        )
    expert_owner = sparse_manager.get_expert_owner_map(
        num_global_experts=num_experts,
        placement_strategy="linear",
    )
    agrs_manager = AgRsAll2AllManager(cpu_group)

    result: dict[str, Any] = {
        "case": case.name,
        "rank": rank,
        "local_tokens": local_tokens,
        "hidden_size": args.hidden_size,
        "top_k": case.top_k,
        "num_global_experts": num_experts,
    }

    sizes = tuple([local_tokens] * world_size)
    agrs_timer = StageTimer()
    sparse_timer = StageTimer()
    fused_timer = StageTimer()
    instrument_agrs(communicator, agrs_timer)
    instrument_sparse_manager(sparse_manager, [sparse_timer, fused_timer])

    # ------------------------------------------------------------------
    # E1: latency of the two backends
    # ------------------------------------------------------------------
    with make_forward_context(rank, sizes):
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        with dp_metadata.sp_local_sizes(sequence_parallel_size=1):
            gathered = agrs_manager.dispatch(
                hidden, topk_weights, topk_ids, is_sequence_parallel=True
            )
            agrs_partial = expert_partial(*gathered, expert_owner, rank)

            def agrs_dispatch() -> None:
                agrs_manager.dispatch(
                    hidden, topk_weights, topk_ids, is_sequence_parallel=True
                )

            def agrs_combine() -> None:
                agrs_manager.combine(agrs_partial, is_sequence_parallel=True)

            for _ in range(args.ramp_iters):
                agrs_dispatch()
                agrs_combine()
            torch.cuda.synchronize()

            def agrs_round() -> None:
                agrs_dispatch()
                agrs_combine()

            result["agrs"] = {
                "dispatch": measure_call(
                    agrs_dispatch, args.warmup, args.trials, timer=agrs_timer
                ),
                "combine": measure_call(
                    agrs_combine, args.warmup, args.trials, timer=agrs_timer
                ),
                "pipelined_round": measure_pipelined(
                    agrs_round, args.warmup, args.trials
                ),
            }

    sparse_result = sparse_manager.dispatch_sparse(
        hidden, topk_weights, topk_ids, expert_owner
    )
    sparse_partial = expert_partial(
        sparse_result.hidden_states,
        sparse_result.topk_weights,
        sparse_result.topk_ids,
        expert_owner,
        rank,
    )

    def sparse_dispatch() -> None:
        sparse_manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)

    def sparse_combine() -> None:
        sparse_manager.combine_sparse(sparse_result, sparse_partial)

    def sparse_round() -> None:
        sparse_dispatch()
        sparse_combine()

    with instrument_d2h([sparse_timer]):
        result["sparse"] = {
            "dispatch": measure_call(
                sparse_dispatch, args.warmup, args.trials, timer=sparse_timer
            ),
            "combine": measure_call(
                sparse_combine, args.warmup, args.trials, timer=sparse_timer
            ),
            "pipelined_round": measure_pipelined(
                sparse_round, args.warmup, args.trials
            ),
        }

    # ------------------------------------------------------------------
    # The same backend with the fused routing layout
    # ------------------------------------------------------------------
    sparse_manager._use_fused_layout = True
    fused_result = sparse_manager.dispatch_sparse(
        hidden, topk_weights, topk_ids, expert_owner
    )
    fused_partial = expert_partial(
        fused_result.hidden_states,
        fused_result.topk_weights,
        fused_result.topk_ids,
        expert_owner,
        rank,
    )

    def fused_dispatch() -> None:
        sparse_manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)

    def fused_combine() -> None:
        sparse_manager.combine_sparse(fused_result, fused_partial)

    def fused_round() -> None:
        fused_dispatch()
        fused_combine()

    with instrument_d2h([fused_timer]):
        result["sparse_fused"] = {
            "dispatch": measure_call(
                fused_dispatch, args.warmup, args.trials, timer=fused_timer
            ),
            "combine": measure_call(
                fused_combine, args.warmup, args.trials, timer=fused_timer
            ),
            "pipelined_round": measure_pipelined(fused_round, args.warmup, args.trials),
        }

    result["launch_overhead"] = measure_launch_overhead(device)

    # ------------------------------------------------------------------
    # E3: the cost of the host round trip
    # ------------------------------------------------------------------
    result["host_roundtrip"] = measure_host_roundtrip(
        pynccl_comm,
        world_size,
        device,
        max(args.trials // 2, 10),
    )

    # ------------------------------------------------------------------
    # E4: the sparse path without the host round trip
    # ------------------------------------------------------------------
    def fixed_dispatch() -> None:
        fixed_capacity_dispatch(
            pynccl_comm,
            cpu_group,
            hidden,
            topk_ids,
            expert_owner,
            rank,
            world_size,
            device,
        )

    fixed_state = fixed_capacity_dispatch(
        pynccl_comm,
        cpu_group,
        hidden,
        topk_ids,
        expert_owner,
        rank,
        world_size,
        device,
    )
    fixed_partial = torch.zeros(
        world_size, local_tokens, args.hidden_size, dtype=torch.float16, device=device
    )

    def fixed_combine() -> None:
        fixed_capacity_combine(
            pynccl_comm,
            cpu_group,
            fixed_state,
            fixed_partial,
            rank,
            world_size,
            local_tokens,
        )

    def fixed_round() -> None:
        fixed_dispatch()
        fixed_combine()

    result["fixed_capacity"] = {
        "dispatch": measure_call(fixed_dispatch, args.warmup, args.trials),
        "combine": measure_call(fixed_combine, args.warmup, args.trials),
        "pipelined_round": measure_pipelined(fixed_round, args.warmup, args.trials),
    }

    # ------------------------------------------------------------------
    # Kernel level profile of both backends
    # ------------------------------------------------------------------
    sparse_manager._use_fused_layout = False
    result["sparse_profile"] = {
        "dispatch": run_profiler(sparse_dispatch, args.profile_iters),
        "combine": run_profiler(sparse_combine, args.profile_iters),
    }
    sparse_manager._use_fused_layout = True
    result["sparse_fused_profile"] = {
        "dispatch": run_profiler(fused_dispatch, args.profile_iters),
        "combine": run_profiler(fused_combine, args.profile_iters),
    }
    sparse_manager._use_fused_layout = False
    with make_forward_context(rank, sizes):
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        with dp_metadata.sp_local_sizes(sequence_parallel_size=1):
            result["agrs_profile"] = {
                "dispatch": run_profiler(agrs_dispatch, args.profile_iters),
                "combine": run_profiler(agrs_combine, args.profile_iters),
            }

    # ------------------------------------------------------------------
    # Payload accounting
    # ------------------------------------------------------------------
    sparse_manager.metrics.reset()
    clean = sparse_manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)
    sparse_manager.combine_sparse(clean, sparse_partial)
    metrics = sparse_manager.metrics
    result["bytes"] = {
        "sparse_dispatch_bytes_sent": metrics.dispatch_bytes_sent,
        "sparse_combine_bytes_sent": metrics.combine_bytes_sent,
        "sparse_count_exchange_bytes": metrics.count_exchange_bytes,
        "sparse_total_bytes_sent": (
            metrics.dispatch_bytes_sent
            + metrics.combine_bytes_sent
            + metrics.count_exchange_bytes
        ),
        "sparse_dispatched_pairs": metrics.dispatched_pairs,
        "sparse_local_pairs": metrics.local_pairs,
        "sparse_local_routes": metrics.local_routes,
        "fixed_capacity_bytes_sent": (
            2 * (world_size - 1) * local_tokens * args.hidden_size * 2
        ),
    }
    total_tokens = local_tokens * world_size
    hidden_bytes = total_tokens * args.hidden_size * 2
    weights_bytes = total_tokens * case.top_k * 4
    ids_bytes = total_tokens * case.top_k * 4
    result["bytes"]["agrs_dispatch_bytes_sent"] = (world_size - 1) * (
        hidden_bytes + weights_bytes + ids_bytes
    )
    result["bytes"]["agrs_combine_bytes_sent"] = (world_size - 1) * hidden_bytes
    result["bytes"]["agrs_total_bytes_sent"] = (
        result["bytes"]["agrs_dispatch_bytes_sent"]
        + result["bytes"]["agrs_combine_bytes_sent"]
    )

    agrs_manager.destroy()
    return result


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
        cases = [
            ProfileCase(tokens, routing, args.top_k)
            for routing in args.routings
            for tokens in args.tokens_per_rank
        ]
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


def aggregate(
    args: argparse.Namespace,
    rank_payloads: list[dict[str, Any]],
) -> dict[str, Any]:
    by_rank = {payload["rank"]: payload["results"] for payload in rank_payloads}
    cases = []
    for case_index in range(len(by_rank[0])):
        rank_results = [by_rank[rank][case_index] for rank in range(args.world_size)]

        def worst(
            path: list[str],
            results: list[dict[str, Any]] = rank_results,
        ) -> float:
            values = []
            for item in results:
                node: Any = item
                for key in path:
                    node = node[key]
                values.append(float(node))
            return max(values)

        agrs_dispatch = worst(["agrs", "dispatch", "round", "p50_us"])
        agrs_combine = worst(["agrs", "combine", "round", "p50_us"])
        sparse_dispatch = worst(["sparse", "dispatch", "round", "p50_us"])
        sparse_combine = worst(["sparse", "combine", "round", "p50_us"])
        fused_dispatch = worst(["sparse_fused", "dispatch", "round", "p50_us"])
        fused_combine = worst(["sparse_fused", "combine", "round", "p50_us"])
        fixed_dispatch = worst(["fixed_capacity", "dispatch", "round", "p50_us"])
        fixed_combine = worst(["fixed_capacity", "combine", "round", "p50_us"])

        # The AgRs payload is modelled for the whole system, every rank
        # reports the same value, so it must not be summed over the ranks.
        agrs_bytes = rank_results[0]["bytes"]["agrs_total_bytes_sent"]
        sparse_bytes = sum(
            item["bytes"]["sparse_total_bytes_sent"] for item in rank_results
        )
        fixed_bytes = sum(
            item["bytes"]["fixed_capacity_bytes_sent"] for item in rank_results
        )

        cases.append(
            {
                "case": rank_results[0]["case"],
                "tokens_per_rank": rank_results[0]["local_tokens"],
                "top_k": rank_results[0]["top_k"],
                "latency_us": {
                    "agrs_dispatch": agrs_dispatch,
                    "agrs_combine": agrs_combine,
                    "agrs_total": agrs_dispatch + agrs_combine,
                    "sparse_dispatch": sparse_dispatch,
                    "sparse_combine": sparse_combine,
                    "sparse_total": sparse_dispatch + sparse_combine,
                    "fused_dispatch": fused_dispatch,
                    "fused_combine": fused_combine,
                    "fused_total": fused_dispatch + fused_combine,
                    "fixed_dispatch": fixed_dispatch,
                    "fixed_combine": fixed_combine,
                    "fixed_total": fixed_dispatch + fixed_combine,
                    "agrs_pipelined": worst(
                        ["agrs", "pipelined_round", "per_round_us"]
                    ),
                    "sparse_pipelined": worst(
                        ["sparse", "pipelined_round", "per_round_us"]
                    ),
                    "fused_pipelined": worst(
                        ["sparse_fused", "pipelined_round", "per_round_us"]
                    ),
                    "fixed_pipelined": worst(
                        ["fixed_capacity", "pipelined_round", "per_round_us"]
                    ),
                },
                "host_us": {
                    "agrs_dispatch": worst(["agrs", "dispatch", "host", "p50_us"]),
                    "agrs_combine": worst(["agrs", "combine", "host", "p50_us"]),
                    "sparse_dispatch": worst(["sparse", "dispatch", "host", "p50_us"]),
                    "sparse_combine": worst(["sparse", "combine", "host", "p50_us"]),
                    "fused_dispatch": worst(
                        ["sparse_fused", "dispatch", "host", "p50_us"]
                    ),
                    "fused_combine": worst(
                        ["sparse_fused", "combine", "host", "p50_us"]
                    ),
                },
                "device_us": {
                    "agrs": worst(["agrs_profile", "dispatch", "device_us_per_iter"])
                    + worst(["agrs_profile", "combine", "device_us_per_iter"]),
                    "sparse": worst(
                        ["sparse_profile", "dispatch", "device_us_per_iter"]
                    )
                    + worst(["sparse_profile", "combine", "device_us_per_iter"]),
                    "fused": worst(
                        ["sparse_fused_profile", "dispatch", "device_us_per_iter"]
                    )
                    + worst(["sparse_fused_profile", "combine", "device_us_per_iter"]),
                },
                "kernel_count": {
                    "agrs": worst(["agrs_profile", "dispatch", "kernel_count_per_iter"])
                    + worst(["agrs_profile", "combine", "kernel_count_per_iter"]),
                    "sparse": worst(
                        ["sparse_profile", "dispatch", "kernel_count_per_iter"]
                    )
                    + worst(["sparse_profile", "combine", "kernel_count_per_iter"]),
                    "fused": worst(
                        ["sparse_fused_profile", "dispatch", "kernel_count_per_iter"]
                    )
                    + worst(
                        ["sparse_fused_profile", "combine", "kernel_count_per_iter"]
                    ),
                },
                "nccl_kernel_count": {
                    "agrs": worst(["agrs_profile", "dispatch", "nccl_count_per_iter"])
                    + worst(["agrs_profile", "combine", "nccl_count_per_iter"]),
                    "sparse": worst(
                        ["sparse_profile", "dispatch", "nccl_count_per_iter"]
                    )
                    + worst(["sparse_profile", "combine", "nccl_count_per_iter"]),
                    "fused": worst(
                        ["sparse_fused_profile", "dispatch", "nccl_count_per_iter"]
                    )
                    + worst(["sparse_fused_profile", "combine", "nccl_count_per_iter"]),
                },
                "bytes": {
                    "agrs": agrs_bytes,
                    "sparse": sparse_bytes,
                    "fixed_capacity": fixed_bytes,
                    "sparse_reduction": 1.0 - sparse_bytes / agrs_bytes,
                    "agrs_effective_gbps": agrs_bytes
                    / 1000.0
                    / max(agrs_dispatch + agrs_combine, 1e-9),
                    "sparse_effective_gbps": sparse_bytes
                    / 1000.0
                    / max(sparse_dispatch + sparse_combine, 1e-9),
                    "fused_effective_gbps": sparse_bytes
                    / 1000.0
                    / max(fused_dispatch + fused_combine, 1e-9),
                },
                "ranks": rank_results,
            }
        )

    return {
        "schema_version": 1,
        "benchmark": "sm70_sparse_ep_profile",
        "git_revision": git_revision(),
        "world_size": args.world_size,
        "hidden_size": args.hidden_size,
        "top_k": args.top_k,
        "num_global_experts": args.num_global_experts,
        "routings": args.routings,
        "warmup": args.warmup,
        "trials": args.trials,
        "profile_iters": args.profile_iters,
        "seed": args.seed,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_names": [
            torch.cuda.get_device_name(index) for index in range(args.world_size)
        ],
        "cases": cases,
    }


def print_summary(output: dict[str, Any]) -> None:
    for case in output["cases"]:
        latency = case["latency_us"]
        device = case["device_us"]
        kernels = case["kernel_count"]
        nccl = case["nccl_kernel_count"]
        payload = case["bytes"]
        print(f"\n=== {case['case']} ===")
        print(
            f"  latency (max rank, p50 round)   AgRs {latency['agrs_total']:8.1f} us"
            f" | sparse {latency['sparse_total']:8.1f} us"
            f" | fused {latency['fused_total']:8.1f} us"
            f" | fixed {latency['fixed_total']:8.1f} us"
        )
        print(
            f"  pipelined round (steady state)    AgRs "
            f"{latency['agrs_pipelined']:8.1f} us"
            f" | sparse {latency['sparse_pipelined']:8.1f} us"
            f" | fused {latency['fused_pipelined']:8.1f} us"
            f" | fixed {latency['fixed_pipelined']:8.1f} us"
        )
        print(
            f"  device busy per round            AgRs {device['agrs']:8.1f} us"
            f" | sparse {device['sparse']:8.1f} us"
            f" | fused {device['fused']:8.1f} us"
        )
        print(
            f"  kernel launches per round        AgRs {kernels['agrs']:8.1f}"
            f" | sparse {kernels['sparse']:8.1f}"
            f" | fused {kernels['fused']:8.1f}"
            f" | nccl AgRs {nccl['agrs']:5.1f} | nccl sparse {nccl['sparse']:5.1f}"
        )
        print(
            f"  payload per rank                 AgRs {payload['agrs']:10d} B"
            f" | sparse {payload['sparse']:10d} B"
            f" ({payload['sparse_reduction'] * 100:.1f} % less)"
            f" | fixed {payload['fixed_capacity']:10d} B"
        )
        for rank_result in case["ranks"]:
            stages = rank_result["sparse"]["dispatch"].get("stages", {})
            if not stages:
                continue
            stage_text = ", ".join(
                f"{name.replace('sparse::', '')}={stats['cpu_us_per_call']:.1f}us"
                for name, stats in stages.items()
            )
            print(f"  rank {rank_result['rank']} sparse stages: {stage_text}")
            fused_stages = rank_result["sparse_fused"]["dispatch"].get("stages", {})
            if fused_stages:
                fused_stage_text = ", ".join(
                    f"{name.replace('sparse::', '')}={stats['cpu_us_per_call']:.1f}us"
                    for name, stats in fused_stages.items()
                )
                print(f"  rank {rank_result['rank']} fused stages: {fused_stage_text}")
            break


def main() -> int:
    args = parse_args()
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method("spawn")

    from vllm.utils.network_utils import get_open_port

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
    print_summary(output)
    print(f"\nWrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
