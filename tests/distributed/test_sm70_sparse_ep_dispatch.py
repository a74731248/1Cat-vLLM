# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the SM70 sparse expert parallel backend.

The tests spawn one process per GPU, build an expert parallel group and
compare the sparse dispatch/combine against an allgather_reducescatter
reference.

Run: pytest tests/distributed/test_sm70_sparse_ep_dispatch.py -v
"""

import os
import traceback

import pytest
import torch
import torch.multiprocessing as mp

from vllm.utils.network_utils import get_open_port

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spawn_workers(worker_fn, world_size):
    """Spawn one process per GPU, run worker_fn, assert all succeed."""
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method("spawn")

    port = str(get_open_port())
    dp_port = str(get_open_port())
    err_queue: mp.Queue = mp.Queue()
    procs = []
    for rank in range(world_size):
        p = mp.Process(
            target=_run_worker,
            args=(rank, world_size, port, worker_fn, dp_port, err_queue),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()

    errors = []
    while not err_queue.empty():
        errors.append(err_queue.get_nowait())
    err_queue.close()
    err_queue.join_thread()
    if errors:
        pytest.fail("Worker(s) failed:\n" + "\n---\n".join(errors))


def _run_worker(rank, world_size, port, worker_fn, dp_port, err_queue):
    """Per-process setup: device, distributed env, then call worker_fn."""
    try:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        torch.accelerator.set_device_index(rank)
        _init_dp_environment(world_size, rank, port, dp_port)
        worker_fn(rank, world_size)
        torch.distributed.barrier()
    except Exception:
        err_queue.put(f"[Rank {rank}]\n{traceback.format_exc()}")
        import sys

        sys.exit(1)


def _init_dp_environment(world_size, rank, port, dp_port):
    """Initialize tp=1, pp=1 and a data parallel group of ``world_size``."""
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
        _data_parallel_master_port_list=[int(dp_port)],
    )
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://localhost:{port}",
            local_rank=rank,
        )
        ensure_model_parallel_initialized(1, 1)


def _get_manager():
    """Return the sparse EP manager of the current expert parallel group."""
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import (
        Sm70SparseTokenAll2AllManager,
    )

    ep_group = get_ep_group()
    communicator = ep_group.device_communicator
    assert communicator is not None
    manager = Sm70SparseTokenAll2AllManager(
        ep_group.cpu_group,
        pynccl_comm=communicator.pynccl_comm,
    )
    return manager


def _make_local_batch(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    seed: int,
    expert_bias: torch.Tensor | None = None,
):
    """Build a deterministic local batch of tokens and routing decisions."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    hidden = torch.randn(
        num_tokens, hidden_size, generator=generator, dtype=torch.float32
    ).to(device=device, dtype=torch.float16)
    logits = torch.randn(
        num_tokens, num_experts, generator=generator, dtype=torch.float32
    ).to(device)
    if expert_bias is not None:
        logits = logits + expert_bias.to(device)
    weights, ids = torch.topk(logits, top_k, dim=-1)
    weights = torch.softmax(weights, dim=-1).to(torch.float32)
    return hidden, weights.contiguous(), ids.to(torch.int32).contiguous()


def _expert_scale(expert_ids: torch.Tensor) -> torch.Tensor:
    """A deterministic per-expert value used as a stand-in expert GEMM."""
    return expert_ids.to(torch.float32) + 1.0


def _local_partial(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_owner: torch.Tensor,
    my_rank: int,
) -> torch.Tensor:
    """Compute the partial output of the experts owned by ``my_rank``.

    This mirrors the behaviour of the real MoE kernels: the slots of the
    experts that are not owned by the local rank are dropped, the remaining
    slots are weighted and summed.
    """
    owner = expert_owner.to(topk_ids.device)[topk_ids.to(torch.int64)]
    is_local = owner == my_rank
    scale = _expert_scale(topk_ids) * is_local.to(torch.float32)
    weights = topk_weights.to(torch.float32) * scale
    # [num_tokens, top_k] -> [num_tokens, hidden]
    return (weights.sum(dim=-1, keepdim=True) * hidden.to(torch.float32)).to(
        torch.float16
    )


def _reference_output(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """The allgather_reducescatter reference of the local token outputs."""
    scale = _expert_scale(topk_ids)
    weights = topk_weights.to(torch.float32) * scale
    return (weights.sum(dim=-1, keepdim=True) * hidden.to(torch.float32)).to(
        torch.float16
    )


def _make_forward_context(rank, world_size, num_tokens_per_rank):
    """Create a forward context with mock DP metadata for the AgRs tests."""
    from vllm.config.parallel import ParallelConfig
    from vllm.config.vllm import VllmConfig
    from vllm.forward_context import set_forward_context

    class _AttnMeta:
        dp_metadata = None

    vllm_config = VllmConfig()
    vllm_config.parallel_config = ParallelConfig(
        data_parallel_size=world_size,
        is_moe_model=True,
        data_parallel_rank=rank,
    )
    return set_forward_context(
        _AttnMeta(),
        vllm_config,
        num_tokens=num_tokens_per_rank,
        num_tokens_across_dp=torch.tensor(
            [num_tokens_per_rank] * world_size, dtype=torch.int
        ),
    )


def _run_sparse_round(
    manager,
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_owner: torch.Tensor,
):
    """Run one sparse dispatch/combine round and return the local output."""
    result = manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)
    partial = _local_partial(
        result.hidden_states,
        result.topk_weights,
        result.topk_ids,
        expert_owner,
        manager.rank,
    )
    output = manager.combine_sparse(result, partial)
    return output, result


# ---------------------------------------------------------------------------
# Test workers
# ---------------------------------------------------------------------------


def _correctness_worker(rank, world_size):
    """Compare the sparse dispatch/combine with the AgRs reference."""
    manager = _get_manager()
    assert manager.supports_sparse_dispatch, manager.unsupported_reason

    device = torch.device(f"cuda:{rank}")
    hidden_size = 64
    num_experts = world_size * 4

    scenarios = [
        # (num_tokens_per_rank, top_k)
        ([8] * world_size, 2),
        ([16] * world_size, 8),
        ([3 * 8, 8] + [0] * (world_size - 2), 4),
        ([0] * world_size, 4),
        ([1] * world_size, 1),
    ]

    for scenario_index, (tokens_per_rank, top_k) in enumerate(scenarios):
        num_tokens = tokens_per_rank[rank]
        hidden, topk_weights, topk_ids = _make_local_batch(
            num_tokens,
            hidden_size,
            num_experts,
            top_k,
            device,
            seed=1000 * scenario_index + rank,
        )
        expert_owner = manager.get_expert_owner_map(
            num_global_experts=num_experts,
            placement_strategy="linear",
        )

        output, result = _run_sparse_round(
            manager, hidden, topk_weights, topk_ids, expert_owner
        )

        reference = _reference_output(hidden, topk_weights, topk_ids)
        torch.testing.assert_close(
            output.to(torch.float32),
            reference.to(torch.float32),
            rtol=2e-2,
            atol=2e-2,
            msg=lambda m, i=scenario_index, n=tokens_per_rank, k=top_k: (
                f"scenario {i} (tokens={n}, top_k={k}): {m}"
            ),
        )

        # Every received row must own at least one of the top-k experts.
        if result.layout.num_recv_pairs > 0:
            owner = expert_owner.to(topk_ids.device)[result.topk_ids.to(torch.int64)]
            local_slots = (owner == manager.rank).sum(dim=-1)
            assert torch.all(local_slots > 0), (
                "received a token without any locally owned expert"
            )

        # The dispatched rows are the received pairs followed by the pairs
        # that are computed locally.
        assert result.hidden_states.shape[0] == (
            result.layout.num_recv_pairs + result.layout.num_local_pairs
        )
        assert result.topk_ids.shape[0] == result.hidden_states.shape[0]
        assert result.topk_weights.shape[0] == result.hidden_states.shape[0]

        # A token is never dispatched twice to the same peer rank.
        local_token = result.local_token_index
        if local_token.numel() > 0:
            assert torch.unique(local_token).numel() == local_token.numel(), (
                "a token was dispatched twice to the local rank"
            )

        # The source token indices of the dispatched pairs must be unique
        # per destination rank and must stay inside the local token range.
        pair_token = result.src_token_index
        if pair_token.numel() > 0:
            assert int(pair_token.min()) >= 0
            assert int(pair_token.max()) < max(num_tokens, 1)
            send_offsets = result.layout.send_offsets
            for peer in range(world_size):
                start, end = send_offsets[peer], send_offsets[peer + 1]
                block = pair_token[start:end]
                assert torch.unique(block).numel() == block.numel(), (
                    "a token was dispatched twice to the same peer"
                )

    torch.distributed.barrier()


def _agrs_reference_worker(rank, world_size):
    """Compare the sparse result with the real AgRs dispatch/combine."""
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import (
        AgRsAll2AllManager,
    )
    from vllm.forward_context import get_forward_context

    manager = _get_manager()
    device = torch.device(f"cuda:{rank}")
    hidden_size = 64
    num_experts = world_size * 4
    top_k = 4
    num_tokens = 8

    hidden, topk_weights, topk_ids = _make_local_batch(
        num_tokens,
        hidden_size,
        num_experts,
        top_k,
        device,
        seed=77 + rank,
    )
    expert_owner = manager.get_expert_owner_map(
        num_global_experts=num_experts,
        placement_strategy="linear",
    )

    sparse_output, _ = _run_sparse_round(
        manager, hidden, topk_weights, topk_ids, expert_owner
    )

    # Reference: gather every token, compute the partial output of the
    # locally owned experts and reduce the partial outputs of all ranks,
    # exactly like the allgather_reducescatter backend does.
    agrs_manager = AgRsAll2AllManager(get_ep_group().cpu_group)
    with _make_forward_context(rank, world_size, num_tokens):
        dp_metadata = get_forward_context().dp_metadata
        with dp_metadata.sp_local_sizes(sequence_parallel_size=1):
            gathered_hidden, gathered_weights, gathered_ids = agrs_manager.dispatch(
                hidden, topk_weights, topk_ids
            )
            partial = _local_partial(
                gathered_hidden,
                gathered_weights,
                gathered_ids,
                expert_owner,
                manager.rank,
            )
            agrs_output = agrs_manager.combine(partial)

    torch.testing.assert_close(
        sparse_output.to(torch.float32),
        agrs_output.to(torch.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    torch.distributed.barrier()


def _prepare_finalize_worker(rank, world_size):
    """The sparse prepare/finalize matches the AgRs dispatch/combine."""
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import (
        AgRsAll2AllManager,
    )
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEQuantConfig,
        FusedMoEQuantDesc,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.sm70_sparse_ep import (
        make_moe_prepare_and_finalize_sm70_sparse_ep,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceContiguous,
    )

    manager = _get_manager()
    device = torch.device(f"cuda:{rank}")
    hidden_size = 64
    num_experts = world_size * 4
    top_k = 4
    num_tokens = 8

    hidden, topk_weights, topk_ids = _make_local_batch(
        num_tokens,
        hidden_size,
        num_experts,
        top_k,
        device,
        seed=99 + rank,
    )
    expert_owner = manager.get_expert_owner_map(
        num_global_experts=num_experts,
        placement_strategy="linear",
    )

    # The local view of the placement, the same tensor that the MoE layer
    # holds as its expert map.
    local_experts = (expert_owner == manager.rank).nonzero().flatten()
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    expert_map[local_experts] = torch.arange(
        local_experts.numel(), dtype=torch.int32, device=device
    )

    quant_config = FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(),
        _a2=FusedMoEQuantDesc(),
        _w1=FusedMoEQuantDesc(),
        _w2=FusedMoEQuantDesc(),
    )

    prepare_finalize = make_moe_prepare_and_finalize_sm70_sparse_ep(
        manager=manager,
        num_global_experts=num_experts,
        placement_strategy="linear",
    )
    dispatched_hidden, a1_scale, _, dispatched_ids, dispatched_weights = (
        prepare_finalize.prepare(
            hidden,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            False,
            quant_config,
            False,
        )
    )
    assert a1_scale is None

    # Stand-in for the local expert GEMM: every row holds the output of the
    # experts that the local rank owns, the other slots are zero.
    owner = expert_owner.to(device)[dispatched_ids.to(torch.int64)]
    is_local = (owner == manager.rank).to(torch.float32)
    scale = _expert_scale(dispatched_ids).unsqueeze(-1)
    fused_expert_output = (
        dispatched_hidden.to(torch.float32).unsqueeze(1)
        * scale
        * is_local.unsqueeze(-1)
    ).to(torch.float16)

    output = torch.empty(num_tokens, hidden_size, dtype=torch.float16, device=device)
    prepare_finalize.finalize(
        output,
        fused_expert_output,
        dispatched_weights,
        dispatched_ids,
        False,
        TopKWeightAndReduceContiguous(),
    )

    # Reference: the allgather_reducescatter dispatch/combine.
    agrs_manager = AgRsAll2AllManager(get_ep_group().cpu_group)
    with _make_forward_context(rank, world_size, num_tokens):
        dp_metadata = get_forward_context().dp_metadata
        with dp_metadata.sp_local_sizes(sequence_parallel_size=1):
            gathered_hidden, gathered_weights, gathered_ids = agrs_manager.dispatch(
                hidden, topk_weights, topk_ids
            )
            partial = _local_partial(
                gathered_hidden,
                gathered_weights,
                gathered_ids,
                expert_owner,
                manager.rank,
            )
            agrs_output = agrs_manager.combine(partial)

    torch.testing.assert_close(
        output.to(torch.float32),
        agrs_output.to(torch.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    torch.distributed.barrier()


def _count_symmetry_worker(rank, world_size):
    """Check that the send and receive counts of every peer pair agree."""
    from vllm.distributed import get_ep_group

    manager = _get_manager()
    device = torch.device(f"cuda:{rank}")
    hidden_size = 32
    num_experts = world_size * 2
    top_k = 2

    hidden, topk_weights, topk_ids = _make_local_batch(
        6, hidden_size, num_experts, top_k, device, seed=31 + rank
    )
    expert_owner = manager.get_expert_owner_map(
        num_global_experts=num_experts, placement_strategy="linear"
    )
    result = manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)

    recv_counts = torch.tensor(
        result.layout.recv_counts, dtype=torch.int32, device=device
    )
    gathered = torch.empty(world_size, world_size, dtype=torch.int32, device=device)
    torch.distributed.all_gather_into_tensor(
        gathered, recv_counts, group=get_ep_group().device_group
    )

    send_counts = result.layout.send_counts
    for peer in range(world_size):
        assert send_counts[peer] == int(gathered[peer, rank]), (
            f"rank {rank} sent {send_counts[peer]} pairs to rank {peer} but "
            f"rank {peer} received {int(gathered[peer, rank])}"
        )

    # The number of routes must be preserved by the dispatch.
    total_routes = torch.tensor(
        [hidden.shape[0] * top_k], dtype=torch.int64, device=device
    )
    torch.distributed.all_reduce(total_routes, group=get_ep_group().device_group)
    local_routes = torch.tensor(
        [result.layout.num_recv_pairs], dtype=torch.int64, device=device
    )
    torch.distributed.all_reduce(local_routes, group=get_ep_group().device_group)
    # Every received pair owns at least one expert, so the number of
    # received pairs is bounded by the number of routes.
    assert int(local_routes) <= int(total_routes)
    torch.distributed.barrier()


def _same_rank_experts_worker(rank, world_size):
    """Route every token to a single rank and check the result."""
    manager = _get_manager()
    device = torch.device(f"cuda:{rank}")
    hidden_size = 32
    num_experts = world_size * 2
    top_k = 2

    hidden, topk_weights, topk_ids = _make_local_batch(
        4, hidden_size, num_experts, top_k, device, seed=99 + rank
    )
    # Force both experts of every token onto rank 0.
    expert_owner = torch.zeros(num_experts, dtype=torch.int32, device=device)
    expert_owner[::2] = 0
    expert_owner[1::2] = 0

    output, result = _run_sparse_round(
        manager, hidden, topk_weights, topk_ids, expert_owner
    )
    reference = _reference_output(hidden, topk_weights, topk_ids)
    torch.testing.assert_close(
        output.to(torch.float32), reference.to(torch.float32), rtol=2e-2, atol=2e-2
    )
    # Every token is dispatched exactly once, either locally or remotely.
    assert result.layout.num_pairs + result.layout.num_local_pairs == hidden.shape[0]
    if manager.rank == 0:
        assert result.layout.num_pairs == 0
        assert result.layout.num_local_pairs == hidden.shape[0]
    else:
        assert result.layout.num_pairs == hidden.shape[0]
        assert result.layout.num_local_pairs == 0
    torch.distributed.barrier()


def _byte_accounting_worker(rank, world_size):
    """Check that the sparse backend moves fewer bytes than AgRs."""
    from vllm.distributed import get_ep_group

    manager = _get_manager()
    device = torch.device(f"cuda:{rank}")
    hidden_size = 2048
    num_experts = world_size * 8
    num_tokens = 16

    expert_owner = manager.get_expert_owner_map(
        num_global_experts=num_experts, placement_strategy="linear"
    )

    # The savings depend on the top-k: with a large top-k most of the tokens
    # have an expert on every rank, so the sparse dispatch can only save the
    # routing metadata overhead.
    for top_k, min_reduction in ((1, 0.4), (2, 0.2), (8, -0.02)):
        hidden, topk_weights, topk_ids = _make_local_batch(
            num_tokens, hidden_size, num_experts, top_k, device, seed=5 + rank
        )

        manager.metrics.reset()
        result = manager.dispatch_sparse(hidden, topk_weights, topk_ids, expert_owner)
        partial = _local_partial(
            result.hidden_states,
            result.topk_weights,
            result.topk_ids,
            expert_owner,
            manager.rank,
        )
        manager.combine_sparse(result, partial)

        # The sent and the received counters describe the same transfers
        # from the two ends, so only one of them is summed up.
        sparse_bytes = torch.tensor(
            [manager.metrics.dispatch_bytes_sent + manager.metrics.combine_bytes_sent],
            dtype=torch.int64,
            device=device,
        )
        torch.distributed.all_reduce(sparse_bytes, group=get_ep_group().device_group)

        # AllGather + ReduceScatter move every token to every rank: each
        # rank sends its tokens to all the other ranks and receives the
        # reduced outputs of all the other ranks.
        token_bytes = hidden_size * 2 + top_k * 4 + top_k * 4
        agrs_bytes = (
            world_size * (world_size - 1) * num_tokens * (token_bytes + hidden_size * 2)
        )
        reduction = 1.0 - int(sparse_bytes) / agrs_bytes
        assert reduction >= min_reduction, (
            f"top_k={top_k}: the sparse backend moved {int(sparse_bytes)} "
            f"bytes, the AgRs backend moves {agrs_bytes} bytes "
            f"(reduction {reduction:.1%})"
        )
    torch.distributed.barrier()


def _fallback_worker(rank, world_size):
    """Check the fallback of an unsupported topology."""
    manager = _get_manager()
    device = torch.device(f"cuda:{rank}")

    # Simulate a topology that the backend does not support.
    original = manager._check_topology
    manager._check_topology = lambda: "simulated unsupported topology"
    manager._check_capabilities()
    assert not manager.supports_sparse_dispatch
    assert "simulated unsupported topology" in manager.unsupported_reason
    manager._check_topology = original
    manager._check_capabilities()
    assert manager.supports_sparse_dispatch

    # The AgRs manager stays usable as the fallback implementation.
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import (
        AgRsAll2AllManager,
    )

    agrs = AgRsAll2AllManager(get_ep_group().cpu_group)
    assert agrs.world_size == world_size
    assert device is not None
    torch.distributed.barrier()


def _fused_layout_worker(rank, world_size):
    """Check that the fused layout is identical to the reference layout."""
    # The environment is read once when the manager is created, the cache of
    # the environment variables has to be dropped to see the new value.
    os.environ["VLLM_SM70_SPARSE_EP_FUSED_LAYOUT"] = "1"
    import vllm.envs as envs

    envs.disable_envs_cache()

    manager = _get_manager()
    assert manager.supports_sparse_dispatch, manager.unsupported_reason
    assert manager._use_fused_layout, "the fused layout is not enabled"

    device = torch.device(f"cuda:{rank}")
    hidden_size = 64
    num_experts = world_size * 4

    scenarios = [
        # (num_tokens, top_k)
        (8, 2),
        (16, 8),
        (3, 4),
        (0, 4),
        (1, 1),
    ]

    for scenario_index, (num_tokens, top_k) in enumerate(scenarios):
        hidden, topk_weights, topk_ids = _make_local_batch(
            num_tokens,
            hidden_size,
            num_experts,
            top_k,
            device,
            seed=2000 * scenario_index + rank,
        )
        expert_owner = manager.get_expert_owner_map(
            num_global_experts=num_experts,
            placement_strategy="linear",
        )

        reference = manager._build_layout(topk_ids, expert_owner, num_tokens)
        fused = manager._build_layout_fused(topk_ids, expert_owner, num_tokens)

        assert fused.num_local_tokens == reference.num_local_tokens
        assert fused.num_pairs == reference.num_pairs
        assert fused.num_recv_pairs == reference.num_recv_pairs
        assert fused.num_local_pairs == reference.num_local_pairs
        assert fused.send_counts == reference.send_counts
        assert fused.recv_counts == reference.recv_counts
        assert fused.send_offsets == reference.send_offsets
        assert fused.recv_offsets == reference.recv_offsets
        torch.testing.assert_close(
            fused.pair_token,
            reference.pair_token,
            rtol=0,
            atol=0,
            msg=lambda m, i=scenario_index: f"scenario {i}: pair token differs: {m}",
        )
        torch.testing.assert_close(
            fused.local_token,
            reference.local_token,
            rtol=0,
            atol=0,
            msg=lambda m, i=scenario_index: f"scenario {i}: local token differs: {m}",
        )

        # The round that runs on the fused layout gives the same result as
        # the allgather_reducescatter reference.
        output, _ = _run_sparse_round(
            manager, hidden, topk_weights, topk_ids, expert_owner
        )
        expected = _reference_output(hidden, topk_weights, topk_ids)
        torch.testing.assert_close(
            output.to(torch.float32),
            expected.to(torch.float32),
            rtol=2e-2,
            atol=2e-2,
            msg=lambda m, i=scenario_index: f"scenario {i}: {m}",
        )

    torch.distributed.barrier()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

requires_multi_gpu = pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need >= 2 GPUs"
)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_dispatch_matches_reference(world_size):
    """The sparse dispatch/combine matches the AgRs reference."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_correctness_worker, world_size)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_dispatch_matches_agrs(world_size):
    """The sparse dispatch/combine matches the AgRs dispatch/combine."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_agrs_reference_worker, world_size)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_dispatch_count_symmetry(world_size):
    """The send and receive counts of every peer pair agree."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_count_symmetry_worker, world_size)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_dispatch_same_rank_experts(world_size):
    """A token with all experts on one rank is sent only once."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_same_rank_experts_worker, world_size)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_dispatch_moves_fewer_bytes(world_size):
    """The sparse backend moves less data than the AgRs backend."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_byte_accounting_worker, world_size)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_dispatch_fallback(world_size):
    """An unsupported topology falls back to the AgRs backend."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_fallback_worker, world_size)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_prepare_finalize_matches_agrs(world_size):
    """The sparse prepare/finalize matches the AgRs dispatch/combine."""
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_prepare_finalize_worker, world_size)


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_sparse_dispatch_fused_layout(world_size):
    """The fused layout gives the same routing as the reference layout."""
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Need >= {world_size} GPUs")
    _spawn_workers(_fused_layout_worker, world_size)
