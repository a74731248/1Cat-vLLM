# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare and finalize steps of the SM70 sparse expert parallel backend.

The allgather_reducescatter backend copies every token to every expert
parallel rank. The sparse backend only sends a token to the ranks that own
one of its top-k experts, which removes most of the redundant traffic on
small batches.

The prepare step replaces the all-gather of the hidden states, the finalize
step replaces the reduce-scatter of the partial outputs. Both steps are
implemented by :class:`Sm70SparseTokenAll2AllManager`, which uses plain NCCL
send/recv.

Only unquantized FP16 activations are supported, the wire format of the
backend is fixed to FP16 hidden states, FP32 router weights and int32 expert
ids.
"""

from __future__ import annotations

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
)


class Sm70SparseEpPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """Prepare and finalize the sparse dispatch/combine of the tokens.

    The prepare step sends every token only to the ranks that own one of its
    top-k experts. The finalize step sends the partial outputs of the peer
    ranks back to the source rank, which sums them with the partial output of
    the local experts.
    """

    def __init__(self, manager, num_global_experts: int, placement_strategy: str):
        self._manager = manager
        self._num_global_experts = num_global_experts
        self._placement_strategy = placement_strategy
        # The dispatch result of the round that is currently in flight.
        self._dispatch_result = None

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def num_dispatchers(self) -> int:
        return self._manager.world_size

    def output_is_reduced(self) -> bool:
        return False

    def _expert_owner_map(self, expert_map: torch.Tensor | None):
        """Return the expert owner map and check it against the local map.

        The owner map is derived from the expert placement strategy, the
        expert map of the layer is the local view of the same placement. A
        mismatch means that the placement is not the expected one (for
        example when EPLB moved the experts), in that case the sparse
        dispatch would silently compute the wrong experts, so the round is
        rejected instead.
        """
        owner = self._manager.get_expert_owner_map(
            num_global_experts=self._num_global_experts,
            placement_strategy=self._placement_strategy,
        )
        if expert_map is not None:
            is_local = expert_map >= 0
            expected = owner == self._manager.rank
            if not torch.equal(is_local.to(expected.device), expected):
                raise RuntimeError(
                    "the SM70 sparse expert parallel backend does not match "
                    "the expert placement of the layer, the expert map and "
                    "the placement strategy disagree"
                )
        return owner

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        """Dispatch only the tokens that are routed to a peer rank."""
        if apply_router_weight_on_input:
            top_k = topk_ids.size(1)
            assert top_k == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        if quant_config.quant_dtype is not None:
            raise NotImplementedError(
                "the SM70 sparse expert parallel backend only supports "
                "unquantized FP16 activations, got "
                f"{quant_config.quant_dtype!r}"
            )
        if a1.dtype != torch.float16:
            raise NotImplementedError(
                "the SM70 sparse expert parallel backend only supports FP16 "
                f"activations, got {a1.dtype}"
            )

        owner = self._expert_owner_map(expert_map)
        result = self._manager.dispatch_sparse(
            a1,
            topk_weights,
            topk_ids,
            owner,
        )
        self._dispatch_result = result

        return (
            result.hidden_states,
            None,
            None,
            result.topk_ids,
            result.topk_weights,
        )

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        """Sum the partial outputs of all the ranks of every token."""
        result = self._dispatch_result
        assert result is not None, (
            "the SM70 sparse expert parallel backend was not prepared"
        )

        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = TopKWeightAndReduceContiguous()

        out = weight_and_reduce_impl.apply(
            output=None,
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

        output.copy_(self._manager.combine_sparse(result, out))
        self._dispatch_result = None


def make_moe_prepare_and_finalize_sm70_sparse_ep(
    manager,
    num_global_experts: int,
    placement_strategy: str = "linear",
) -> Sm70SparseEpPrepareAndFinalize:
    return Sm70SparseEpPrepareAndFinalize(
        manager=manager,
        num_global_experts=num_global_experts,
        placement_strategy=placement_strategy,
    )
