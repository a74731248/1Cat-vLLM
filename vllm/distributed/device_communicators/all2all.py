# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import P2POp

import vllm.envs as envs
from vllm.distributed import get_dp_group, get_ep_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    has_flashinfer_nvlink_one_sided,
    has_flashinfer_nvlink_two_sided,
)
from vllm.utils.import_utils import has_deep_ep, has_mori

from .base_device_communicator import All2AllManagerBase, Cache

if has_flashinfer_nvlink_two_sided():
    from flashinfer.comm import Mapping  # type: ignore[import-not-found]
    from flashinfer.comm.mnnvl import MnnvlConfig  # type: ignore[import-not-found]
    from flashinfer.comm.trtllm_alltoall import (
        MnnvlMoe,  # type: ignore[import-not-found]
    )

if has_flashinfer_nvlink_one_sided():
    from flashinfer.comm import Mapping  # type: ignore[import-not-found]
    from flashinfer.comm.mnnvl import MnnvlConfig  # type: ignore[import-not-found]
    from flashinfer.comm.trtllm_moe_alltoall import (
        MoeAlltoAll,  # type: ignore[import-not-found]
        moe_a2a_get_workspace_size_per_rank,
    )


logger = init_logger(__name__)


class AgRsAll2AllManager(All2AllManagerBase):
    """
    An implementation of all2all communication based on
    all-gather (dispatch) and reduce-scatter (combine).
    """

    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Gather hidden_states and router_logits from all dp ranks.
        """
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        dist_group = get_ep_group() if is_sequence_parallel else get_dp_group()
        assert sizes[dist_group.rank_in_group] == hidden_states.shape[0]

        tensors_to_gather = [hidden_states, router_logits]
        if extra_tensors is not None:
            tensors_to_gather.extend(extra_tensors)

        gathered_tensors = dist_group.all_gatherv(
            tensors_to_gather,
            dim=0,
            sizes=sizes,
        )

        if extra_tensors is not None:
            return (gathered_tensors[0], gathered_tensors[1], gathered_tensors[2:])
        return gathered_tensors[0], gathered_tensors[1]

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Gather hidden_states and router_logits from all dp ranks.
        """
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        dist_group = get_ep_group() if is_sequence_parallel else get_dp_group()
        assert sizes[dist_group.rank_in_group] == hidden_states.shape[0]

        tensors_to_gather = [hidden_states, topk_weights, topk_ids]
        if extra_tensors is not None:
            tensors_to_gather.extend(extra_tensors)

        gathered_tensors = dist_group.all_gatherv(
            tensors_to_gather,
            dim=0,
            sizes=sizes,
        )

        hidden_states = gathered_tensors[0]
        topk_weights = gathered_tensors[1]
        topk_ids = gathered_tensors[2]

        if extra_tensors is None:
            return hidden_states, topk_weights, topk_ids

        return hidden_states, topk_weights, topk_ids, gathered_tensors[3:]

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Reduce-scatter hidden_states across all dp ranks.
        """
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None

        dist_group = get_ep_group() if is_sequence_parallel else get_dp_group()
        hidden_states = dist_group.reduce_scatterv(hidden_states, dim=0, sizes=sizes)
        return hidden_states

    def destroy(self):
        pass


# ---------------------------------------------------------------------------
# SM70 (V100) sparse expert parallel token dispatch/combine
# ---------------------------------------------------------------------------

# The sparse backend is an experimental V100-only backend. It is deliberately
# restricted to a small set of topologies so that an unsupported setup can be
# rejected at startup and fall back to allgather_reducescatter instead of
# failing in the middle of a forward pass.
_SM70_SPARSE_EP_WORLD_SIZES = (2, 4, 8)
_SM70_SPARSE_EP_COMPUTE_CAPABILITY = (7, 0)


@dataclass
class Sm70SparseEpMetrics:
    """Cumulative traffic counters of the SM70 sparse EP backend.

    The byte counters describe the logical payload that crosses the NVLink,
    i.e. they exclude NCCL protocol headers and any in-transit relaying.
    The ``*_sent`` and the ``*_received`` counters describe the same
    transfers from the two ends, so the total traffic of the system is the
    sum of the ``*_sent`` counters over all ranks (or, equivalently, the sum
    of the ``*_received`` counters).
    """

    dispatch_calls: int = 0
    dispatch_bytes_sent: int = 0
    dispatch_bytes_received: int = 0
    combine_bytes_sent: int = 0
    combine_bytes_received: int = 0
    count_exchange_bytes: int = 0
    dispatched_pairs: int = 0
    local_pairs: int = 0
    local_routes: int = 0

    def reset(self) -> None:
        self.dispatch_calls = 0
        self.dispatch_bytes_sent = 0
        self.dispatch_bytes_received = 0
        self.combine_bytes_sent = 0
        self.combine_bytes_received = 0
        self.count_exchange_bytes = 0
        self.dispatched_pairs = 0
        self.local_pairs = 0
        self.local_routes = 0


@dataclass
class Sm70SparseEpLayout:
    """Routing layout of a single sparse dispatch round.

    A "pair" is a (token, destination rank) tuple. The hidden state of a token
    is sent once to every peer rank that owns at least one of its top-k
    experts. The experts that are owned by the local rank are computed
    locally, those pairs never cross the interconnect.

    Attributes:
        num_local_tokens: Number of tokens owned by the local rank.
        num_pairs: Number of (token, peer rank) pairs sent by the local rank.
        num_recv_pairs: Number of pairs received from the peer ranks.
        num_local_pairs: Number of (token, local rank) pairs that stay local.
        pair_token: int32 tensor of shape ``[num_pairs]`` holding the local
            token index of every dispatched pair, sorted by
            ``(destination rank, token index)``.
        local_token: int32 tensor of shape ``[num_local_pairs]`` holding the
            local token index of every locally computed pair.
        send_counts: Number of pairs sent to every peer rank.
        recv_counts: Number of pairs received from every peer rank.
        send_offsets: Prefix sums of ``send_counts`` (``len == world_size + 1``).
        recv_offsets: Prefix sums of ``recv_counts`` (``len == world_size + 1``).
    """

    num_local_tokens: int
    num_pairs: int
    num_recv_pairs: int
    num_local_pairs: int
    pair_token: torch.Tensor
    local_token: torch.Tensor
    send_counts: list[int]
    recv_counts: list[int]
    send_offsets: list[int]
    recv_offsets: list[int]


@dataclass
class Sm70SparseEpDispatchResult:
    """Result of a sparse dispatch round.

    The dispatched tensors are laid out as ``[num_recv_pairs + num_local_pairs,
    ...]``: the first rows are the pairs that were received from the peer
    ranks, the last rows are the pairs that are computed locally.
    ``topk_ids`` keeps the *global* expert ids so that the local MoE kernels
    drop the experts that they do not own exactly like they do in the
    allgather_reducescatter path.
    """

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    layout: Sm70SparseEpLayout
    src_token_index: torch.Tensor
    local_token_index: torch.Tensor


class Sm70SparseTokenAll2AllManager(All2AllManagerBase):
    """Sparse token dispatch/combine backend for SM70 expert parallelism.

    The allgather_reducescatter backend copies every token to every rank.
    This backend only sends a token to the ranks that own one of its top-k
    experts, which removes most of the redundant traffic on small batches.

    The dispatch is implemented with plain NCCL send/recv:

    1. the destination rank of every (token, top-k slot) route is computed
       from the global expert ids;
    2. the routes are grouped per peer, so every peer owns a contiguous block;
    3. the per-peer pair counts are exchanged with a single small all-gather;
    4. the hidden states and the routing metadata are exchanged with one
       grouped NCCL send/recv;
    5. the local experts run unchanged on the received rows;
    6. the per-token partial outputs are returned to the source rank, which
       accumulates them with a scatter-add.

    Unsupported topologies (wrong compute capability, multi-node expert
    parallel groups, missing P2P support, ...) are rejected when the manager
    is created, and the caller falls back to allgather_reducescatter.
    """

    def __init__(self, cpu_group, tcp_store_group=None, *, pynccl_comm=None):
        super().__init__(cpu_group, tcp_store_group)

        self.pynccl_comm = pynccl_comm
        self.metrics = Sm70SparseEpMetrics()
        self._expert_owner_maps: dict[tuple[int, str], torch.Tensor] = {}
        self._use_fused_layout = envs.VLLM_SM70_SPARSE_EP_FUSED_LAYOUT
        self._sparse_enabled = False
        self._unsupported_reason = "capability check did not run"
        self._check_capabilities()

    # ------------------------------------------------------------------
    # Capability gating
    # ------------------------------------------------------------------
    @property
    def supports_sparse_dispatch(self) -> bool:
        """Whether the sparse dispatch/combine path can be used."""
        return self._sparse_enabled

    @property
    def unsupported_reason(self) -> str:
        """Why the sparse backend is unavailable (empty when it is enabled)."""
        return self._unsupported_reason

    def _check_capabilities(self) -> None:
        reason: str | None = None
        if not current_platform.is_cuda():
            reason = "the sparse EP backend requires a CUDA platform"
        elif self.pynccl_comm is None or self.pynccl_comm.disabled:
            reason = "the NCCL communicator is not available"
        elif self.world_size not in _SM70_SPARSE_EP_WORLD_SIZES:
            reason = (
                f"expert parallel world size {self.world_size} is outside the "
                f"supported set {list(_SM70_SPARSE_EP_WORLD_SIZES)}"
            )
        else:
            reason = self._check_topology()

        if reason is None:
            self._sparse_enabled = True
            self._unsupported_reason = ""
            logger.info(
                "SM70 sparse EP backend is enabled (world_size=%d, device=%s).",
                self.world_size,
                self.pynccl_comm.device,
            )
        else:
            self._sparse_enabled = False
            self._unsupported_reason = reason
            logger.warning(
                "SM70 sparse EP backend is unavailable (%s). "
                "Falling back to allgather_reducescatter.",
                reason,
            )

    def _check_topology(self) -> str | None:
        """Return why this rank cannot use the sparse dispatch.

        Only the checks that are local to the worker are done here. The
        topology of the GPUs is checked with NVML in the process that builds
        the configuration, because a concurrent NVML query in every worker
        corrupts the peer mappings of the driver and makes the CUDA kernels
        that run afterwards fail with an illegal memory access.
        """
        device = self.pynccl_comm.device
        capability = torch.cuda.get_device_capability(device)
        if capability != _SM70_SPARSE_EP_COMPUTE_CAPABILITY:
            return (
                f"compute capability {capability[0]}.{capability[1]} is not "
                f"{_SM70_SPARSE_EP_COMPUTE_CAPABILITY[0]}."
                f"{_SM70_SPARSE_EP_COMPUTE_CAPABILITY[1]}"
            )

        device_count = torch.cuda.device_count()
        if device_count < self.world_size:
            return (
                f"the expert parallel group spans {self.world_size} ranks but "
                f"only {device_count} GPUs are visible, multi-node expert "
                f"parallelism is not supported"
            )

        ranks = list(dist.get_process_group_ranks(self.cpu_group))
        expected = list(range(ranks[0], ranks[0] + self.world_size))
        if ranks != expected:
            return f"the expert parallel group is not node local (global ranks {ranks})"

        return None

    # ------------------------------------------------------------------
    # Expert ownership
    # ------------------------------------------------------------------
    def get_expert_owner_map(
        self,
        num_global_experts: int,
        placement_strategy: str = "linear",
    ) -> torch.Tensor:
        """Return the global expert id -> owning rank map.

        The map is derived from the expert placement strategy, exactly like
        :func:`determine_expert_map` derives the per-rank expert map, so that
        the sparse backend and the local MoE kernels always agree on which
        rank owns which expert.
        """
        key = (num_global_experts, placement_strategy)
        cached = self._expert_owner_maps.get(key)
        if cached is not None:
            return cached

        if placement_strategy == "round_robin":
            owner = (
                torch.arange(num_global_experts, dtype=torch.int32) % self.world_size
            )
        else:
            owner = torch.zeros(num_global_experts, dtype=torch.int32)
            base = num_global_experts // self.world_size
            remainder = num_global_experts % self.world_size
            for rank in range(self.world_size):
                local_num_experts = base + (1 if rank < remainder else 0)
                start = rank * base + min(rank, remainder)
                owner[start : start + local_num_experts] = rank

        owner = owner.to(self.pynccl_comm.device)
        self._expert_owner_maps[key] = owner
        return owner

    # ------------------------------------------------------------------
    # Sparse dispatch
    # ------------------------------------------------------------------
    def dispatch_sparse(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_owner: torch.Tensor,
    ) -> Sm70SparseEpDispatchResult:
        """Dispatch only the tokens that are routed to a peer rank.

        Args:
            hidden_states: Local hidden states of shape ``[num_tokens, H]``.
            topk_weights: Local router weights of shape ``[num_tokens, K]``.
            topk_ids: Local global expert ids of shape ``[num_tokens, K]``.
            expert_owner: Global expert id -> owning rank map.

        Returns:
            The hidden states and the routing metadata of the received pairs
            followed by the pairs that are computed locally.
        """
        assert self._sparse_enabled, (
            f"the SM70 sparse EP backend is unavailable: {self._unsupported_reason}"
        )
        assert hidden_states.dtype == torch.float16, (
            "the SM70 sparse EP backend only supports FP16 activations, got "
            f"{hidden_states.dtype}"
        )
        assert topk_ids.shape == topk_weights.shape, (
            f"topk ids {topk_ids.shape} and weights {topk_weights.shape} "
            f"must have the same shape"
        )

        device = hidden_states.device
        num_tokens, hidden_size = hidden_states.shape
        top_k = topk_ids.shape[1]
        world_size = self.world_size

        if self._use_fused_layout:
            layout = self._build_layout_fused(
                topk_ids=topk_ids,
                expert_owner=expert_owner,
                num_tokens=num_tokens,
            )
        else:
            layout = self._build_layout(
                topk_ids=topk_ids,
                expert_owner=expert_owner,
                num_tokens=num_tokens,
            )

        pair_token = layout.pair_token
        send_hidden = hidden_states.index_select(0, pair_token.to(torch.int64))
        send_meta = self._pack_meta(
            topk_ids.index_select(0, pair_token.to(torch.int64)),
            topk_weights.index_select(0, pair_token.to(torch.int64)),
            pair_token,
        )

        recv_hidden = torch.empty(
            layout.num_recv_pairs,
            hidden_size,
            dtype=hidden_states.dtype,
            device=device,
        )
        recv_meta = torch.empty(
            layout.num_recv_pairs,
            2 * top_k + 1,
            dtype=torch.int32,
            device=device,
        )

        ops = []
        for peer in range(world_size):
            if peer == self.rank:
                continue
            send_start, send_end = (
                layout.send_offsets[peer],
                layout.send_offsets[peer + 1],
            )
            recv_start, recv_end = (
                layout.recv_offsets[peer],
                layout.recv_offsets[peer + 1],
            )
            if send_end > send_start:
                ops.append(
                    self._make_p2p_op(
                        torch.distributed.isend,
                        send_hidden[send_start:send_end],
                        peer,
                    )
                )
                ops.append(
                    self._make_p2p_op(
                        torch.distributed.isend,
                        send_meta[send_start:send_end],
                        peer,
                    )
                )
            if recv_end > recv_start:
                ops.append(
                    self._make_p2p_op(
                        torch.distributed.irecv,
                        recv_hidden[recv_start:recv_end],
                        peer,
                    )
                )
                ops.append(
                    self._make_p2p_op(
                        torch.distributed.irecv,
                        recv_meta[recv_start:recv_end],
                        peer,
                    )
                )
        if ops:
            self.pynccl_comm.batch_isend_irecv(ops)

        recv_topk_ids, recv_topk_weights = self._unpack_meta(recv_meta, top_k)

        # The pairs that belong to the local experts are computed locally and
        # are appended to the received rows.
        local_token = layout.local_token
        local_hidden = hidden_states.index_select(0, local_token.to(torch.int64))
        local_ids = topk_ids.index_select(0, local_token.to(torch.int64))
        local_weights = topk_weights.index_select(0, local_token.to(torch.int64))

        dispatched_hidden = torch.cat([recv_hidden, local_hidden], dim=0)
        dispatched_ids = torch.cat([recv_topk_ids, local_ids], dim=0)
        dispatched_weights = torch.cat([recv_topk_weights, local_weights], dim=0)

        bytes_per_pair = (
            hidden_size * hidden_states.element_size() + (2 * top_k + 1) * 4
        )
        self.metrics.dispatch_calls += 1
        self.metrics.dispatched_pairs += layout.num_pairs
        self.metrics.local_pairs += layout.num_local_pairs
        self.metrics.local_routes += num_tokens * top_k
        self.metrics.dispatch_bytes_sent += layout.num_pairs * bytes_per_pair
        self.metrics.dispatch_bytes_received += layout.num_recv_pairs * bytes_per_pair
        self.metrics.count_exchange_bytes += world_size * world_size * 4

        return Sm70SparseEpDispatchResult(
            hidden_states=dispatched_hidden,
            topk_weights=dispatched_weights,
            topk_ids=dispatched_ids,
            layout=layout,
            src_token_index=pair_token,
            local_token_index=local_token,
        )

    def combine_sparse(
        self,
        result: Sm70SparseEpDispatchResult,
        partial_output: torch.Tensor,
    ) -> torch.Tensor:
        """Return the per-token partial outputs and accumulate them locally.

        ``partial_output`` holds the output of the local experts for every
        dispatched row. The rows of the peer ranks are sent back to their
        source rank, which sums the partial results of all ranks that owned
        one of the experts of the token. The locally computed rows are added
        to the output directly.
        """
        layout = result.layout
        device = partial_output.device
        hidden_size = partial_output.shape[1]
        world_size = self.world_size

        send_buf = torch.empty(
            layout.num_pairs,
            hidden_size,
            dtype=partial_output.dtype,
            device=device,
        )

        ops = []
        for peer in range(world_size):
            if peer == self.rank:
                continue
            send_start, send_end = (
                layout.send_offsets[peer],
                layout.send_offsets[peer + 1],
            )
            recv_start, recv_end = (
                layout.recv_offsets[peer],
                layout.recv_offsets[peer + 1],
            )
            if recv_end > recv_start:
                ops.append(
                    self._make_p2p_op(
                        torch.distributed.isend,
                        partial_output[recv_start:recv_end],
                        peer,
                    )
                )
            if send_end > send_start:
                ops.append(
                    self._make_p2p_op(
                        torch.distributed.irecv,
                        send_buf[send_start:send_end],
                        peer,
                    )
                )
        if ops:
            self.pynccl_comm.batch_isend_irecv(ops)

        output = torch.zeros(
            layout.num_local_tokens,
            hidden_size,
            dtype=torch.float32,
            device=device,
        )
        if layout.num_pairs > 0:
            output.index_add_(
                0,
                result.src_token_index.to(torch.int64),
                send_buf.to(torch.float32),
            )
        if layout.num_local_pairs > 0:
            local_partial = partial_output[layout.num_recv_pairs :]
            output.index_add_(
                0,
                result.local_token_index.to(torch.int64),
                local_partial.to(torch.float32),
            )

        self.metrics.combine_bytes_sent += layout.num_recv_pairs * (
            hidden_size * partial_output.element_size()
        )
        self.metrics.combine_bytes_received += layout.num_pairs * (
            hidden_size * partial_output.element_size()
        )

        return output.to(partial_output.dtype)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _build_layout(
        self,
        topk_ids: torch.Tensor,
        expert_owner: torch.Tensor,
        num_tokens: int,
    ) -> Sm70SparseEpLayout:
        """Compute the routing layout of the local tokens.

        The computation is fully on device; a single host transfer is used to
        learn the per-peer pair counts, which are required to size the NCCL
        send/recv buffers.
        """
        world_size = self.world_size
        device = topk_ids.device
        top_k = topk_ids.shape[1]
        my_rank = self.rank

        flat_ids = topk_ids.reshape(-1).to(torch.int64)
        dest = expert_owner.to(torch.int64).index_select(0, flat_ids)
        token = torch.arange(num_tokens, device=device, dtype=torch.int64)
        token = token.repeat_interleave(top_k)

        # Sorting by (destination, token) groups the routes per peer and
        # makes the duplicate routes of one token collapse into a single pair.
        key = dest * (num_tokens + 1) + token
        sorted_key, sort_index = torch.sort(key)
        sorted_dest = dest.index_select(0, sort_index)
        sorted_token = token.index_select(0, sort_index)

        is_new = torch.ones_like(sorted_key, dtype=torch.bool)
        is_new[1:] = sorted_key[1:] != sorted_key[:-1]
        # The experts of the local rank are computed locally, only the pairs
        # of the peer ranks have to be exchanged.
        is_remote = is_new & (sorted_dest != my_rank)
        is_local = is_new & (sorted_dest == my_rank)

        # Number of unique (destination, token) pairs per peer.
        pair_counts = torch.zeros(world_size, dtype=torch.int32, device=device)
        pair_counts.scatter_add_(0, sorted_dest, is_remote.to(torch.int32))

        # Exchange the per-peer counts. Every rank publishes the counts of
        # all peers, so a single all-gather is enough.
        counts = torch.empty(world_size, world_size, dtype=torch.int32, device=device)
        self.pynccl_comm.all_gather(counts, pair_counts)

        # Single host synchronization: the peer counts and the number of pairs
        # are needed to size the send/recv buffers.
        host_info = torch.empty(
            world_size * world_size + 2, dtype=torch.int32, device=device
        )
        host_info[: world_size * world_size] = counts.reshape(-1)
        host_info[world_size * world_size] = pair_counts.sum()
        host_info[world_size * world_size + 1] = is_local.sum()
        host_info = host_info.cpu()

        counts_host = host_info[: world_size * world_size].view(world_size, world_size)
        num_pairs = int(host_info[world_size * world_size])
        num_local_pairs = int(host_info[world_size * world_size + 1])
        send_counts = counts_host[self.rank].tolist()
        recv_counts = counts_host[:, self.rank].tolist()

        send_offsets = _prefix_sums(send_counts)
        recv_offsets = _prefix_sums(recv_counts)

        # Compact the unique pairs into dense buffers. The buffers are sized
        # with the worst case number of pairs so that no extra host
        # synchronization is needed; the dropped routes are redirected to a
        # dump slot.
        max_remote = num_tokens * min(top_k, world_size)
        pair_token = _compact_token_indices(is_remote, sorted_token, max_remote, device)
        local_token = _compact_token_indices(is_local, sorted_token, num_tokens, device)

        return Sm70SparseEpLayout(
            num_local_tokens=num_tokens,
            num_pairs=num_pairs,
            num_recv_pairs=recv_offsets[-1],
            num_local_pairs=num_local_pairs,
            pair_token=pair_token[:num_pairs].contiguous(),
            local_token=local_token[:num_local_pairs].contiguous(),
            send_counts=send_counts,
            recv_counts=recv_counts,
            send_offsets=send_offsets,
            recv_offsets=recv_offsets,
        )

    def _build_layout_fused(
        self,
        topk_ids: torch.Tensor,
        expert_owner: torch.Tensor,
        num_tokens: int,
    ) -> Sm70SparseEpLayout:
        """Compute the routing layout with a single kernel.

        The reference layout sorts every route and compacts the result with
        a chain of small operators, which costs about fifty kernel launches
        per dispatch round. On a V100 host the CPU time of those launches
        is larger than the collective that follows them.

        The fused layout computes the same result with one kernel: every
        program of the kernel owns one destination rank and collects the
        tokens that route to it. The rows of the result are concatenated in
        peer order, which gives the same pair list as the reference layout.
        """
        world_size = self.world_size
        my_rank = self.rank
        device = topk_ids.device

        # The import is local because the layout kernel lives next to the
        # MoE layers, which import the distributed package themselves.
        from vllm.model_executor.layers.fused_moe.sm70_sparse_ep_layout import (
            fused_sparse_ep_layout,
        )

        # One buffer holds the counts that are exchanged and the number of
        # local pairs, so that a single device to host copy is enough.
        counts_buf = torch.empty(
            world_size * (world_size + 1) + 1, dtype=torch.int32, device=device
        )
        pair_token, counts_buf = fused_sparse_ep_layout(
            topk_ids,
            expert_owner,
            my_rank,
            world_size,
            counts_buf,
        )

        # Exchange the per-peer counts. Every rank publishes the counts of
        # all peers, so a single all-gather is enough. The count of the own
        # rank is zero, the local pairs are counted in the last entry.
        counts = counts_buf[world_size : world_size + world_size * world_size].view(
            world_size, world_size
        )
        self.pynccl_comm.all_gather(counts, counts_buf[:world_size])

        # Single host synchronization: the peer counts and the number of
        # local pairs are needed to size the send/recv buffers.
        host_info = counts_buf[world_size:].cpu()

        num_local_pairs = int(host_info[world_size * world_size])
        # The counts are read as a flat list, the row of the own rank holds
        # the pairs that are sent and the column of the own rank holds the
        # pairs that are received.
        counts_flat = host_info[: world_size * world_size].tolist()
        send_counts = counts_flat[my_rank * world_size : (my_rank + 1) * world_size]
        recv_counts = counts_flat[my_rank::world_size]

        send_offsets = _prefix_sums(send_counts)
        recv_offsets = _prefix_sums(recv_counts)

        # Every row of the layout holds the tokens of one peer rank, the
        # rows are concatenated in peer order to get the dense pair list.
        blocks = [pair_token[peer, : send_counts[peer]] for peer in range(world_size)]
        pair_token_dense = torch.cat(blocks)

        return Sm70SparseEpLayout(
            num_local_tokens=num_tokens,
            num_pairs=send_offsets[-1],
            num_recv_pairs=recv_offsets[-1],
            num_local_pairs=num_local_pairs,
            pair_token=pair_token_dense,
            local_token=pair_token[my_rank, :num_local_pairs],
            send_counts=send_counts,
            recv_counts=recv_counts,
            send_offsets=send_offsets,
            recv_offsets=recv_offsets,
        )

    @staticmethod
    def _pack_meta(
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        src_token_index: torch.Tensor,
    ) -> torch.Tensor:
        """Pack the routing metadata into a single int32 buffer.

        Layout of the ``[num_pairs, 2 * top_k + 1]`` buffer:

        - ``[0, top_k)``: the global expert ids;
        - ``[top_k, 2 * top_k)``: the router weights, bitcast to int32;
        - ``[2 * top_k]``: the source token index.
        """
        num_pairs, top_k = topk_ids.shape
        meta = torch.empty(
            num_pairs, 2 * top_k + 1, dtype=torch.int32, device=topk_ids.device
        )
        meta[:, :top_k] = topk_ids.to(torch.int32)
        meta[:, top_k : 2 * top_k] = topk_weights.to(torch.float32).view(torch.int32)
        meta[:, 2 * top_k] = src_token_index.to(torch.int32)
        return meta

    @staticmethod
    def _unpack_meta(
        meta: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inverse of :meth:`_pack_meta`."""
        topk_ids = meta[:, :top_k].contiguous()
        weights = meta.view(torch.float32)[:, top_k : 2 * top_k].contiguous()
        return topk_ids, weights

    def _make_p2p_op(self, op, tensor: torch.Tensor, peer: int):
        """Build a P2P operation for the NCCL communicator of this group."""
        p2p_op = P2POp(op, tensor, group=self.cpu_group, group_peer=peer)
        p2p_op.op = op
        p2p_op.tensor = tensor
        p2p_op.peer = peer
        p2p_op.group_peer = peer
        return p2p_op

    # ------------------------------------------------------------------
    # allgather_reducescatter compatible interface
    # ------------------------------------------------------------------
    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        raise NotImplementedError(
            "the SM70 sparse EP backend routes tokens instead of router "
            "logits and does not implement dispatch_router_logits"
        )

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        raise NotImplementedError(
            "the SM70 sparse EP backend routes tokens instead of router "
            "logits and does not implement dispatch"
        )

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        raise NotImplementedError(
            "the SM70 sparse EP backend combines partial outputs with "
            "combine_sparse() and does not implement combine"
        )

    def destroy(self):
        pass


def _prefix_sums(counts: list[int]) -> list[int]:
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return offsets


def _compact_token_indices(
    mask: torch.Tensor,
    sorted_token: torch.Tensor,
    max_pairs: int,
    device: torch.device,
) -> torch.Tensor:
    """Compact the token indices of the routes selected by ``mask``.

    The result is a dense buffer of ``max_pairs + 1`` entries: the selected
    routes are stored at the front, the dropped routes are redirected to the
    last (dump) slot so that the buffer size stays independent of the data.
    """
    position = torch.cumsum(mask.to(torch.int64), 0) - 1
    position = torch.where(mask, position, torch.full_like(position, max_pairs))
    values = torch.zeros(max_pairs + 1, dtype=torch.int32, device=device)
    values.scatter_(0, position, sorted_token.to(torch.int32))
    return values


class DeepEPAll2AllManagerBase(All2AllManagerBase):
    """
    All2All communication based on DeepEP High-Throughput kernels.
    """

    def __init__(self, cpu_group, tcp_store_group=None):
        assert has_deep_ep(), (
            "DeepEP kernels not found. Please follow https://github.com/vllm-project/vllm/blob/main/tools/ep_kernels/README.md"
            " to install DeepEP kernels."
        )  # noqa
        super().__init__(cpu_group, tcp_store_group)
        self.handle_cache = Cache()

        # This is the DeepEP default. Stick to it till we can establish
        # reasonable defaults based on profiling.
        self.num_sms = 20

    def get_handle(self, kwargs):
        raise NotImplementedError

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        raise NotImplementedError

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        raise NotImplementedError

    def destroy(self):
        with self.handle_cache._lock:
            for _, handle in self.handle_cache._cache.items():
                handle.destroy()
            self.handle_cache._cache.clear()


class DeepEPHTAll2AllManager(DeepEPAll2AllManagerBase):
    """
    All2All communication based on DeepEP High-Throughput kernels.
    """

    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def _make_all2all_kwargs(self) -> dict[Any, Any]:
        # Defaults for internode and intranode are taken from DeepEP tests.
        num_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
        num_rdma_bytes = None
        num_qps_per_rank = None

        if self.internode and not envs.VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE:
            num_rdma_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
            num_qps_per_rank = self.num_sms // 2
        else:
            num_rdma_bytes = 0
            num_qps_per_rank = 1

        assert num_rdma_bytes is not None
        assert num_qps_per_rank is not None
        # TODO: remove platform-specific logic
        # once ROCm DeepEP is updated with the latest APIs.
        kwargs = dict(
            group=self.cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=False,
            num_qps_per_rank=num_qps_per_rank,
            explicitly_destroy=True,
        )
        return kwargs

    def get_handle(self, kwargs):
        assert len(kwargs) == 0, (
            "DeepEPHTAll2AllManager expects no arguments. All the required "
            "args are computed in the Manager itself."
        )

        import deep_ep  # type: ignore[import-not-found]

        buffer_kwargs = self._make_all2all_kwargs()
        logger.debug("DeepEP all2all args %s", buffer_kwargs)
        handle: deep_ep.Buffer = self.handle_cache.get_or_create(
            buffer_kwargs, deep_ep.Buffer
        )
        return handle

    def set_num_sms(self, num_sms: int):
        import deep_ep  # type: ignore[import-not-found]

        # Right now the buffers are sized for only what the kernels were
        # created with. So we can only reduce the number of SMS used
        # but not increase it.
        if num_sms > self.num_sms:
            num_sms = self.num_sms
        deep_ep.Buffer.set_num_sms(num_sms)


class DeepEPLLAll2AllManager(DeepEPAll2AllManagerBase):
    """
    All2All communication based on DeepEP Low-Latency kernels.
    """

    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def _make_all2all_kwargs(
        self,
        max_num_tokens_per_dp_rank: int,
        token_hidden_size: int,
        num_ep_ranks: int,
        num_global_experts: int,
        num_local_experts: int,
    ) -> dict[Any, Any]:
        """
        max_num_tokens_per_dp_rank : the maximum number of tokens a DP rank
          can dispatch all the ranks must hold the same value.
        token_hidden_size: the hidden dimension of each token.
        num_ep_ranks: the number of EP group ranks.
        num_global_experts: Number of experts in the model.
        num_local_experts: Number of experts in an EP rank.
        """
        import deep_ep  # type: ignore[import-not-found]

        # Defaults for internode and intranode are taken from DeepEP tests.
        num_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
        num_qps_per_rank = num_local_experts
        num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=max_num_tokens_per_dp_rank,
            hidden=token_hidden_size,
            num_ranks=num_ep_ranks,
            num_experts=num_global_experts,
        )

        assert num_rdma_bytes is not None
        # TODO: remove platform-specific logic
        # once ROCm DeepEP is updated with the latest APIs.
        kwargs = dict(
            group=self.cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=num_qps_per_rank,
            allow_nvlink_for_low_latency_mode=True,
            allow_mnnvl=envs.VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL,
            explicitly_destroy=True,
        )
        return kwargs

    def get_handle(self, kwargs):
        """
        The kwargs for DeepEPLLAll2AllManager is dictated by
        _make_all2all_kwargs.
        """
        import deep_ep  # type: ignore[import-not-found]

        buffer_kwargs = self._make_all2all_kwargs(**kwargs)
        logger.debug("DeepEP all2all args %s", buffer_kwargs)
        handle: deep_ep.Buffer = self.handle_cache.get_or_create(
            buffer_kwargs, deep_ep.Buffer
        )
        return handle

    # DeepEP LL uses RDMA so no SMs are used for communication
    def max_sms_used(self) -> int | None:
        return 0


@dataclass
class _NixlEPBufferState:
    buffer: Any
    connected_ep_size: int
    active_ep_size: int


class NixlEPAll2AllManager(All2AllManagerBase):
    """
    All2All communication based on NIXL EP kernels.
    This backend supports elastic EP with dynamic rank connection/disconnection.
    """

    _buffer: _NixlEPBufferState | None = None
    _lock = threading.RLock()

    def __init__(self, cpu_group, tcp_store_group=None):
        assert tcp_store_group is not None
        super().__init__(cpu_group, tcp_store_group)

        self.max_num_ep_ranks = envs.VLLM_NIXL_EP_MAX_NUM_RANKS

    def _init_buffer(
        self,
        max_num_tokens_per_dp_rank: int,
        token_hidden_size: int,
        num_experts_per_rank: int,
    ) -> None:
        from nixl_ep import Buffer  # type: ignore[import-not-found]

        max_num_global_experts = self.max_num_ep_ranks * num_experts_per_rank
        num_rdma_bytes = Buffer.get_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=max_num_tokens_per_dp_rank,
            hidden=token_hidden_size,
            num_ranks=self.max_num_ep_ranks,
            num_experts=max_num_global_experts,
        )
        assert NixlEPAll2AllManager._buffer is None, (
            "NIXL EP buffer already initialized"
        )
        buffer = Buffer(
            rank=self.rank,
            tcp_store_group=self.tcp_store_group.store,
        )
        buffer.update_memory_buffers(
            num_ranks=self.max_num_ep_ranks,
            num_experts_per_rank=num_experts_per_rank,
            num_rdma_bytes=num_rdma_bytes,
        )
        ranks_to_connect = list(range(self.world_size))
        buffer.connect_ranks(ranks_to_connect)
        NixlEPAll2AllManager._buffer = _NixlEPBufferState(
            buffer=buffer,
            connected_ep_size=self.world_size,
            active_ep_size=self.world_size,
        )

    def _connect_to_ep_size(self, ep_size: int, *, make_active: bool) -> None:
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        if ep_size <= state.connected_ep_size:
            return

        state.buffer.set_tcp_store_group(self.tcp_store_group.store)
        ranks_to_connect = list(range(state.connected_ep_size, ep_size))
        state.buffer.connect_ranks(ranks_to_connect, activate=make_active)
        state.connected_ep_size = ep_size
        if make_active:
            state.active_ep_size = ep_size

    def _disconnect_to_ep_size(self, ep_size: int) -> None:
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        if ep_size >= state.connected_ep_size:
            return

        state.buffer.set_tcp_store_group(self.tcp_store_group.store)
        ranks_to_disconnect = list(range(ep_size, state.connected_ep_size))
        state.buffer.disconnect_ranks(ranks_to_disconnect)
        state.connected_ep_size = ep_size
        state.active_ep_size = min(state.active_ep_size, ep_size)

    def _unmask_connected_ranks(self, target_ep_size: int) -> None:
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        state.buffer.set_tcp_store_group(self.tcp_store_group.store)
        if target_ep_size <= state.active_ep_size:
            return
        assert state.connected_ep_size >= target_ep_size

        for rank in range(state.active_ep_size, target_ep_size):
            state.buffer.update_mask_buffer(rank, mask=False)
        state.active_ep_size = target_ep_size

    def _stage_ep_size(self) -> None:
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        target_ep_size = self.world_size

        # Scale-up can safely connect standby ranks while leaving them masked.
        # Scale-down must not disconnect active ranks until commit.
        if target_ep_size > state.connected_ep_size:
            self._connect_to_ep_size(target_ep_size, make_active=False)

    def commit_staged_state(self) -> None:
        """Commit staged NIXL EP state to the active communication set."""
        with NixlEPAll2AllManager._lock:
            assert NixlEPAll2AllManager._buffer is not None
            state = NixlEPAll2AllManager._buffer
            target_ep_size = self.world_size

            if target_ep_size < state.connected_ep_size:
                self._disconnect_to_ep_size(target_ep_size)
            elif target_ep_size > state.connected_ep_size:
                self._connect_to_ep_size(target_ep_size, make_active=True)

            self._unmask_connected_ranks(target_ep_size)

    def _ensure_ep_size(self, *, stage: bool) -> None:
        if stage:
            self._stage_ep_size()
        else:
            self.commit_staged_state()

    def get_handle(self, kwargs):
        with NixlEPAll2AllManager._lock:
            stage = bool(kwargs.get("stage", False))
            state = NixlEPAll2AllManager._buffer
            if state is None:
                assert not stage, (
                    "NIXL EP staged initialization requires an existing buffer"
                )
                max_num_tokens_per_dp_rank = kwargs["max_num_tokens_per_dp_rank"]
                num_experts_per_rank = (
                    kwargs["num_global_experts"] // kwargs["num_ep_ranks"]
                )
                self._init_buffer(
                    max_num_tokens_per_dp_rank=max_num_tokens_per_dp_rank,
                    token_hidden_size=kwargs["token_hidden_size"],
                    num_experts_per_rank=num_experts_per_rank,
                )
            else:
                self._ensure_ep_size(stage=stage)

            assert NixlEPAll2AllManager._buffer is not None
            handle = NixlEPAll2AllManager._buffer.buffer
            return handle

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        raise NotImplementedError

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        raise NotImplementedError

    def destroy(self):
        # NOTE(yongji): NIXLEPAll2AllManager instance is recreated during
        # scale-up/down, so we cannot destroy the persistent buffer here.
        assert NixlEPAll2AllManager._buffer is not None
        buffer = NixlEPAll2AllManager._buffer.buffer
        buffer.set_tcp_store_group(None)

    # NIXL EP uses RDMA so no SMs are used for communication
    def max_sms_used(self) -> int | None:
        return 0


class FlashInferNVLinkTwoSidedManager(All2AllManagerBase):
    """
    All2All communication based on flashinfer all2allv/two-sided NVLink kernels.
    """

    # This type lint could be removed after all of the work in
    # https://github.com/vllm-project/vllm/issues/26533 done.
    rank: int
    world_size: int

    def __init__(self, cpu_group, tcp_store_group=None):
        assert has_flashinfer_nvlink_two_sided(), (
            "flashinfer all2all module not found. Please install/check flashinfer"
        )  # noqa
        super().__init__(cpu_group, tcp_store_group)
        logger.debug(
            "Initialize for flashinfer All2All rank=%d, world size=%d",
            self.rank,
            self.world_size,
        )
        self.initialized = False
        self.alltoall_info = None

    def initialize(
        self,
        world_size: int,
        rank: int,
        gpus_per_node: int,
    ):
        """Initialize workspace"""
        if self.initialized:
            return

        self.cleanup()
        logger.debug("making map: rank=%d, world size=%d", rank, world_size)
        self.mapping = Mapping(
            world_size,
            rank,
            gpus_per_node,
            tp_size=world_size,
        )

        from vllm.distributed.device_communicators.mnnvl_compat import (
            CustomCommunicator,
        )

        # MNNVL workspace is allocated per rank in the comm_backend's group; the
        # flashinfer kernel asserts workspace.size(0) == moe_ep_size, so the backend
        # must span the EP group (= DP*PCP*TP), not the DP group.
        ep_config = MnnvlConfig(
            comm_backend=CustomCommunicator(self.cpu_group),
            fabric_page_size=1 << 29,  # 512MB
            allocation_granularity=0,  # Auto-detect
        )

        self.workspace_tensor = MnnvlMoe.get_moe_workspaces(self.mapping, ep_config)
        self.prepare_workspace_tensor = MnnvlMoe.get_moe_prepare_workspace(
            self.mapping, ep_config
        )

        self.world_size = world_size
        self.rank = rank
        self.gpus_per_node = gpus_per_node
        self.initialized = True

        logger.info(
            "FlashInfer All2All initialized for rank %s, size %s", rank, world_size
        )

    def ensure_alltoall_workspace_initialized(self):
        """Ensure workspace is initialized"""
        if not has_flashinfer_nvlink_two_sided():
            return False

        if self.world_size <= 1:
            return False

        if not self.initialized:
            self.initialize(
                world_size=self.world_size,
                rank=self.rank,
                gpus_per_node=torch.accelerator.device_count,
            )
        return self.initialized

    def get_handle(self, kwargs):
        return self

    def cleanup(self):
        """Clean up workspace"""
        if (
            self.initialized
            and self.workspace_tensor is not None
            and self.prepare_workspace_tensor is not None
        ):
            try:
                del self.workspace_tensor
                del self.prepare_workspace_tensor
            except Exception as e:
                logger.warning("Failed to cleanup FlashInfer workspace: %s", e)
            finally:
                self.workspace_tensor = None
                self.prepare_workspace_tensor = None
                self.mapping = None
                self.initialized = False


class FlashInferNVLinkOneSidedManager(All2AllManagerBase):
    """
    All2All communication based on FlashInfer's MoeAlltoAll/One-sided NVLink kernel.
    This is a newer kernel from trtllm that should perform better than the kernel
    used by flashinfer_nvlink_two_sided.
    """

    rank: int
    world_size: int

    def __init__(self, cpu_group):
        assert has_flashinfer_nvlink_one_sided(), (
            "flashinfer trtllm_moe_alltoall module not found. "
            "Please install/check flashinfer"
        )
        super().__init__(cpu_group)
        logger.debug(
            "Initialize FlashInfer One-sided NVLink rank=%d, world size=%d",
            self.rank,
            self.world_size,
        )
        self.initialized = False
        self.moe_alltoall: MoeAlltoAll | None = None
        self.mapping = None
        self.workspace_size = 0
        self.max_num_tokens = 0
        self.top_k = 0
        self.num_experts = 0

    def initialize(
        self,
        max_num_tokens: int,
        top_k: int,
        num_experts: int,
        hidden_size: int,
        dispatch_dtype_bytes_per_elem: int = 0,
        dispatch_scale_bytes_per_token: int = 0,
    ):
        """Initialize (or grow) the MoeAlltoAll workspace."""
        if dispatch_dtype_bytes_per_elem == 0:
            hidden_bytes = hidden_size // 2
        else:
            hidden_bytes = hidden_size * dispatch_dtype_bytes_per_elem
        total_dispatch_payload_size_per_token = (
            hidden_bytes
            + dispatch_scale_bytes_per_token
            + top_k * 4  # int32 topks ids
            + top_k * 4  # float32 topk weights
        )
        combine_payload_size_per_token = hidden_size * 2  # bf16 hidden states
        needed_workspace_size = moe_a2a_get_workspace_size_per_rank(
            ep_size=self.world_size,
            max_num_tokens=max_num_tokens,
            total_dispatch_payload_size_per_token=total_dispatch_payload_size_per_token,
            combine_payload_size_per_token=combine_payload_size_per_token,
        )
        # workspace_size and max_num_tokens are kernel-side max-bounds, so
        # heterogeneous MoE layers (e.g. NVFP4 base + bf16 MTP head) only
        # need the shared workspace grown to the union. top_k and num_experts
        # must match across layers: top_k is a strict-equality assert at
        # dispatch (FlashInfer csrc/trtllm_moe_alltoall.cu), and num_experts
        # feeds the expert-to-rank routing math, so any mismatch would crash
        # or silently corrupt routing. All ranks see the same MoE layers in
        # the same order with identical shapes, so the skip / rebuild
        # branches are taken consistently across ranks.
        if self.initialized:
            assert top_k == self.top_k, (
                "FlashInfer one-sided MoeAlltoAll does not support "
                f"heterogeneous top_k across MoE layers (got {top_k}, "
                f"was built with {self.top_k})"
            )
            assert num_experts == self.num_experts, (
                "FlashInfer one-sided MoeAlltoAll does not support "
                f"heterogeneous num_experts across MoE layers (got "
                f"{num_experts}, was built with {self.num_experts})"
            )
            if (
                needed_workspace_size <= self.workspace_size
                and max_num_tokens <= self.max_num_tokens
            ):
                return

        self.workspace_size = max(self.workspace_size, needed_workspace_size)
        self.max_num_tokens = max(self.max_num_tokens, max_num_tokens)
        self.top_k = top_k
        self.num_experts = num_experts

        self.cleanup()
        gpus_per_node = torch.accelerator.device_count()
        logger.debug(
            "Making One-sided NVLink mapping: rank=%d, world size=%d",
            self.rank,
            self.world_size,
        )
        self.mapping = Mapping(
            self.world_size,
            self.rank,
            gpus_per_node,
            tp_size=self.world_size,
            moe_ep_size=self.world_size,
        )

        from vllm.distributed.device_communicators.mnnvl_compat import (
            CustomCommunicator,
        )

        # MNNVL workspace is allocated per rank in the comm_backend's group; the
        # flashinfer kernel asserts workspace.size(0) == moe_ep_size, so the backend
        # must span the EP group (= DP*PCP*TP), not the DP group.
        ep_config = MnnvlConfig(
            comm_backend=CustomCommunicator(self.cpu_group),
        )

        self.moe_alltoall = MoeAlltoAll(
            mapping=self.mapping,
            max_num_tokens=self.max_num_tokens,
            top_k=self.top_k,
            num_experts=self.num_experts,
            workspace_size_per_rank=self.workspace_size,
            mnnvl_config=ep_config,
        )

        self.gpus_per_node = gpus_per_node
        self.initialized = True

        logger.info(
            "FlashInfer One-sided NVLink initialized for rank %s, size %s",
            self.rank,
            self.world_size,
        )
        # Scope barrier to the EP group: with PP, different EP groups can
        # rebuild a different number of times if their MoE layers have
        # different shape sequences, so a world-level barrier would deadlock.
        dist.barrier(group=self.cpu_group)

    def get_handle(self, kwargs):
        return self

    def cleanup(self):
        """Clean up resources."""
        if self.initialized and self.moe_alltoall is not None:
            try:
                del self.moe_alltoall
            except Exception as e:
                logger.warning(
                    "Failed to cleanup FlashInfer One-sided NVLink workspace: %s", e
                )
            finally:
                self.moe_alltoall = None
                self.mapping = None
                self.initialized = False


class MoriAll2AllManager(All2AllManagerBase):
    def __init__(self, cpu_group, all2all_backend: str):
        assert has_mori(), (
            "MoRI kernels not found. Please follow https://github.com/ROCm/mori/blob/main/README.md"
            " to install MoRI kernels."
        )  # noqa
        assert all2all_backend in (
            "mori_high_throughput",
            "mori_low_latency",
        ), f"unsupported MoRI all2all backend: {all2all_backend!r}"
        import mori

        super().__init__(cpu_group)
        self._all2all_backend = all2all_backend
        self.handle_cache = Cache()

        torch._C._distributed_c10d._register_process_group("mori", cpu_group)
        mori.shmem.shmem_torch_process_group_init("mori")

    def _make_all2all_kwargs(
        self,
        rank: int,
        num_ep_ranks: int,
        input_dtype: torch.dtype,
        quant_dtype: torch.dtype,
        token_hidden_size: int,
        scale_dim: int,
        scale_type_size: int,
        max_num_tokens_per_dp_rank: int,
        num_local_experts: int,
        num_experts_per_token: int,
    ):
        import mori  # type: ignore[import-not-found]

        from vllm.platforms.rocm import on_gfx942, on_gfx950

        assert on_gfx942() or on_gfx950(), (
            "mori currently only support arch gfx942 and gfx950"
        )

        if not self.internode:
            # single node
            kernel_type = mori.ops.EpDispatchCombineKernelType.IntraNode
            rdma_block_num = 0
            warp_num_per_block = 16
            block_num = 80
        else:
            # Multi-node: kernel follows --all2all-backend (mirrors deepep_* split).
            # mori_low_latency → InterNodeV1LL; mori_high_throughput → V1.
            if self._all2all_backend == "mori_low_latency":
                kernel_type = mori.ops.EpDispatchCombineKernelType.InterNodeV1LL
            else:
                kernel_type = mori.ops.EpDispatchCombineKernelType.InterNodeV1
            if on_gfx942():
                warp_num_per_block = 16
                block_num = 32
                rdma_block_num = 16
            elif on_gfx950():
                warp_num_per_block = 8
                block_num = 64
                rdma_block_num = 32
            else:
                raise NotImplementedError(
                    "mori currently only support arch gfx942 and gfx950"
                )

        return dict(
            rank=rank,
            world_size=num_ep_ranks,
            data_type=quant_dtype,
            hidden_dim=token_hidden_size,
            scale_dim=scale_dim,
            scale_type_size=scale_type_size,
            max_token_type_size=input_dtype.itemsize,
            max_num_inp_token_per_rank=max_num_tokens_per_dp_rank,
            num_experts_per_rank=num_local_experts,
            num_experts_per_token=num_experts_per_token,
            warp_num_per_block=warp_num_per_block,
            block_num=block_num,
            kernel_type=kernel_type,
            rdma_block_num=rdma_block_num,
            gpu_per_node=min(8, num_ep_ranks),
        )

    def _make_handle(self, **kwargs):
        import mori  # type: ignore[import-not-found]

        mori_config = mori.ops.EpDispatchCombineConfig(**kwargs)
        handle = mori.ops.EpDispatchCombineOp(mori_config)
        return handle

    def get_handle(self, kwargs):
        import mori  # type: ignore[import-not-found]

        mori_kwargs = self._make_all2all_kwargs(**kwargs)
        logger.debug("MoRI all2all args %s", mori_kwargs)
        handle: mori.ops.EpDispatchCombineOp = self.handle_cache.get_or_create(
            mori_kwargs, self._make_handle
        )
        return handle
