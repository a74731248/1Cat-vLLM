# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused routing layout for the SM70 sparse expert parallel backend.

The reference layout of the backend sorts every ``(token, top-k slot)``
route to group the routes per peer rank. That is about fifty small CUDA
kernels per dispatch round, and on a V100 host the CPU time of those
launches is larger than the collective that follows them.

This module computes the same layout with a single Triton kernel. The
result is bit identical to the reference layout:

* ``pair_token[p]`` holds the tokens that route at least one of their
  top-k experts to the rank ``p``, in ascending token order;
* the tokens of the local rank are the ones that are computed locally.

The kernel keeps the ascending order by computing, for every destination
rank, the prefix sum of the per token hits and writing the token index to
the slot that belongs to it. The order does not have to match the
reference, the wire format carries the source token index of every pair,
but a stable order keeps the byte counters and the tests comparable.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _sparse_ep_route_kernel(
        topk_ids_ptr,
        owner_ptr,
        num_tokens,
        top_k,
        my_rank,
        world_size,
        pair_token_ptr,
        pair_count_ptr,
        BLOCK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Collect the tokens that route to the rank of this program.

        Every program handles one destination rank. It walks the tokens in
        blocks, checks whether one of the top-k experts of the token is
        owned by the rank and writes the token index into the slot that
        the prefix sum of the hits gives to it.
        """
        peer = tl.program_id(0)
        row_ptr = pair_token_ptr + peer * num_tokens
        written = 0

        for start in range(0, num_tokens, BLOCK_T):
            offs_t = start + tl.arange(0, BLOCK_T)
            offs_k = tl.arange(0, BLOCK_K)
            mask = (offs_t[:, None] < num_tokens) & (offs_k[None, :] < top_k)
            expert_ids = tl.load(
                topk_ids_ptr + offs_t[:, None] * top_k + offs_k[None, :],
                mask=mask,
                other=0,
            )
            owners = tl.load(owner_ptr + expert_ids, mask=mask, other=-1)
            hit = tl.sum((owners == peer).to(tl.int32), axis=1) > 0
            hit_int = hit.to(tl.int32)
            slot = tl.cumsum(hit_int, axis=0) - 1 + written
            tl.store(row_ptr + slot, offs_t.to(tl.int32), mask=hit)
            written += tl.sum(hit_int, axis=0)

        if peer == my_rank:
            # The exchange vector of a rank holds zero for the rank itself,
            # the local pairs are counted in the last entry of the buffer.
            tl.store(
                pair_count_ptr + my_rank + tl.arange(0, 1),
                tl.zeros([1], tl.int32),
            )
            tl.store(
                pair_count_ptr + world_size * (world_size + 1) + tl.arange(0, 1),
                written + tl.zeros([1], tl.int32),
            )
        else:
            tl.store(
                pair_count_ptr + peer + tl.arange(0, 1),
                written + tl.zeros([1], tl.int32),
            )


def fused_sparse_ep_layout(
    topk_ids: torch.Tensor,
    expert_owner: torch.Tensor,
    my_rank: int,
    world_size: int,
    counts_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the routing layout of the local tokens with one kernel.

    Args:
        topk_ids: Global expert ids of every token, shape
            ``[num_tokens, top_k]`` and dtype int32.
        expert_owner: Owning rank of every global expert, shape
            ``[num_experts]`` and dtype int32.
        my_rank: The rank of the caller.
        world_size: The number of ranks of the expert parallel group.
        counts_buf: Optional int32 buffer with
            ``world_size * (world_size + 1) + 1`` entries. The kernel writes
            the number of pairs of every peer rank into its first
            ``world_size`` entries and the number of local pairs into its
            last entry. The space in between is reserved for the output of
            the count exchange, so that a single device to host copy brings
            the counts of all the peers to the host.

    Returns:
        A tuple of the token index buffer of shape
        ``[world_size, num_tokens]`` and the count buffer. The row
        ``my_rank`` of the token buffer holds the tokens that are computed
        locally.
    """
    if not HAS_TRITON:
        raise RuntimeError(
            "the fused SM70 sparse EP layout needs Triton, which is not "
            "available in this environment"
        )

    num_tokens, top_k = topk_ids.shape
    device = topk_ids.device
    pair_token = torch.empty(world_size, num_tokens, dtype=torch.int32, device=device)
    if counts_buf is None:
        counts_buf = torch.empty(
            world_size * (world_size + 1) + 1, dtype=torch.int32, device=device
        )
    if num_tokens == 0:
        counts_buf.zero_()
        return pair_token, counts_buf

    block_k = max(triton.next_power_of_2(top_k), 1)
    block_t = 128 if num_tokens >= 128 else max(triton.next_power_of_2(num_tokens), 1)
    _sparse_ep_route_kernel[(world_size,)](
        topk_ids,
        expert_owner,
        num_tokens,
        top_k,
        my_rank,
        world_size,
        pair_token,
        counts_buf,
        BLOCK_T=block_t,
        BLOCK_K=block_k,
    )
    return pair_token, counts_buf
