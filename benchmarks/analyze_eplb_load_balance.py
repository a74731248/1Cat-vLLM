# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Estimate the expert load balance of an expert parallel deployment.

The tool simulates the router of a MoE model, computes the work that every
expert parallel rank has to do and compares the static expert placement with
the placement that the EPLB policy selects.

Three numbers are reported for the placement:

- ``pairs``: the number of ``(token, expert)`` pairs that a rank owns. This
  is the work of the expert GEMM of the rank.
- ``tokens``: the number of tokens that a rank has to receive from the other
  ranks. This is the traffic of the dispatch and the combine step.

The imbalance of a placement is ``max(rank load) / mean(rank load)``. It is
the factor by which the slowest rank is slower than the average rank, so it
is the factor by which the step can be sped up when the placement is
balanced.

Two definitions are reported for the pairs, because they answer different
questions.

- ``layerwise``: the sum of the per layer maximum divided by the sum of the
  per layer mean. The layers run one after the other, so this is the factor
  by which the slowest rank of the slowest layer slows the step down.
- ``rankwise``: the sum of the per rank maximum over the layers divided by
  the sum of the per rank mean over the layers. This is the definition that
  the ``balancedness`` value of the EPLB log uses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate the expert load balance with and without EPLB."
    )
    parser.add_argument(
        "--num-experts", type=int, default=256, help="Number of logical experts."
    )
    parser.add_argument("--top-k", type=int, default=8, help="Experts per token.")
    parser.add_argument(
        "--world-size", type=int, default=4, help="Number of expert parallel ranks."
    )
    parser.add_argument(
        "--tokens-per-rank",
        type=int,
        default=1,
        help="Number of tokens that every rank routes in one step.",
    )
    parser.add_argument(
        "--num-moe-layers", type=int, default=40, help="Number of MoE layers."
    )
    parser.add_argument(
        "--num-redundant-experts",
        type=int,
        default=0,
        help="Number of redundant experts that EPLB may use.",
    )
    parser.add_argument(
        "--skew",
        type=float,
        default=0.0,
        help=(
            "Skew of the routing distribution. 0.0 is uniform, 1.0 is a "
            "Zipf distribution over the expert ids."
        ),
    )
    parser.add_argument(
        "--correlated",
        action="store_true",
        help=(
            "Route the same experts on every rank. A deployment that sends "
            "the same prompt to every data parallel rank produces this kind "
            "of traffic."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json")
    return parser.parse_args()


def expert_probabilities(num_experts: int, skew: float) -> np.ndarray:
    """Return the probability of every expert."""
    if skew <= 0.0:
        return np.full(num_experts, 1.0 / num_experts, dtype=np.float64)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    weights = ranks ** (-skew)
    return weights / weights.sum()


def sample_routing(
    rng: np.random.Generator,
    num_experts: int,
    top_k: int,
    num_tokens: int,
    probabilities: np.ndarray,
) -> np.ndarray:
    """Return the expert ids of every token, shape ``[num_tokens, top_k]``."""
    # Sample without replacement, the router never picks the same expert
    # twice for one token.
    cumulative = np.cumsum(probabilities)
    picks = np.empty((num_tokens, top_k), dtype=np.int64)
    for token in range(num_tokens):
        uniforms = rng.random(top_k)
        candidates = np.clip(np.searchsorted(cumulative, uniforms), 0, num_experts - 1)
        unique: list[int] = []
        for candidate in candidates:
            while int(candidate) in unique:
                candidate = int(rng.integers(0, num_experts))
            unique.append(int(candidate))
        picks[token] = unique
    return picks


def rank_loads(
    routing: np.ndarray,
    origin: np.ndarray,
    num_experts: int,
    world_size: int,
    placement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pairs and the received tokens of every rank for one layer.

    Args:
        routing: Expert ids of every token, shape ``[num_tokens, top_k]``.
        origin: Rank that routed every token, shape ``[num_tokens]``.
        num_experts: Number of logical experts.
        world_size: Number of expert parallel ranks.
        placement: Logical expert of every physical slot, shape
            ``[num_experts]``. The physical slots of a rank are a contiguous
            block, exactly like the linear placement.

    Returns:
        The number of ``(token, expert)`` pairs that a rank computes and the
        number of tokens that a rank receives from the other ranks.
    """
    experts_per_rank = num_experts // world_size
    slot_of_expert = np.empty(num_experts, dtype=np.int64)
    for slot, logical in enumerate(placement):
        slot_of_expert[logical] = slot
    rank_of_slot = np.arange(num_experts, dtype=np.int64) // experts_per_rank

    pairs = np.zeros(world_size, dtype=np.int64)
    received = np.zeros(world_size, dtype=np.int64)
    for token_experts, token_origin in zip(routing, origin):
        ranks = rank_of_slot[slot_of_expert[token_experts]]
        counts = np.bincount(ranks, minlength=world_size)
        pairs += counts
        remote = counts > 0
        remote[token_origin] = False
        received += remote
    return pairs, received


def summarize(
    per_layer_pairs: list[np.ndarray],
    per_layer_received: list[np.ndarray],
) -> dict[str, Any]:
    """Return the balance of a placement over all the layers."""
    pairs = np.stack(per_layer_pairs)
    received = np.stack(per_layer_received)

    # The sum of the per layer maximum over the sum of the per layer mean.
    pairs_layer_max = float(pairs.max(axis=1).sum())
    pairs_layer_mean = float(pairs.mean(axis=1).sum())
    received_layer_max = float(received.max(axis=1).sum())
    received_layer_mean = float(received.mean(axis=1).sum())

    # The sum of the per rank maximum over the layers, divided by the sum
    # of the per rank mean over the layers. This is the definition that the
    # balancedness value of the EPLB log uses.
    pairs_rank_max = float(pairs.max(axis=0).sum())
    pairs_rank_mean = float(pairs.mean(axis=0).sum())
    received_rank_max = float(received.max(axis=0).sum())
    received_rank_mean = float(received.mean(axis=0).sum())

    return {
        "pairs_per_rank": pairs.sum(axis=0).tolist(),
        "received_per_rank": received.sum(axis=0).tolist(),
        "pairs_layerwise_imbalance": (
            pairs_layer_max / pairs_layer_mean if pairs_layer_mean else 0.0
        ),
        "received_layerwise_imbalance": (
            received_layer_max / received_layer_mean if received_layer_mean else 0.0
        ),
        "pairs_rankwise_imbalance": (
            pairs_rank_max / pairs_rank_mean if pairs_rank_mean else 0.0
        ),
        "received_rankwise_imbalance": (
            received_rank_max / received_rank_mean if received_rank_mean else 0.0
        ),
        # The balancedness of the EPLB log, the rankwise definition.
        "balancedness_pairs": (
            pairs_rank_mean / pairs_rank_max if pairs_rank_max else 0.0
        ),
        "balancedness_received": (
            received_rank_mean / received_rank_max if received_rank_max else 0.0
        ),
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from vllm.distributed.eplb.policy.default import DefaultEplbPolicy

    num_experts = args.num_experts
    world_size = args.world_size
    if num_experts % world_size != 0:
        raise ValueError("the number of experts must be divisible by the world size")

    rng = np.random.default_rng(args.seed)
    probabilities = expert_probabilities(num_experts, args.skew)
    num_tokens = world_size * args.tokens_per_rank
    origin = np.repeat(np.arange(world_size), args.tokens_per_rank)

    identity = np.arange(num_experts, dtype=np.int64)
    if args.correlated:
        # Every rank routes to the same experts, the traffic of a deployment
        # that sends the same prompt to every data parallel rank. Every layer
        # has its own router, so every layer picks its own experts.
        routings = []
        for _ in range(args.num_moe_layers):
            shared = sample_routing(
                rng, num_experts, args.top_k, args.tokens_per_rank, probabilities
            )
            routings.append(np.tile(shared, (world_size, 1)))
    else:
        routings = [
            sample_routing(rng, num_experts, args.top_k, num_tokens, probabilities)
            for _ in range(args.num_moe_layers)
        ]

    # The static placement puts the logical expert i into the physical slot
    # i, the physical slots of a rank are a contiguous block.
    static_pairs: list[np.ndarray] = []
    static_received: list[np.ndarray] = []
    expert_load = np.zeros((args.num_moe_layers, num_experts), dtype=np.float64)
    for layer, routing in enumerate(routings):
        expert_load[layer] = np.bincount(routing.reshape(-1), minlength=num_experts)
        pairs, received = rank_loads(routing, origin, num_experts, world_size, identity)
        static_pairs.append(pairs)
        static_received.append(received)

    num_physical = num_experts + args.num_redundant_experts
    new_phy2log = (
        DefaultEplbPolicy.rebalance_experts(
            torch.from_numpy(expert_load),
            num_replicas=num_physical,
            num_groups=num_experts,
            num_nodes=1,
            num_ranks=world_size,
            old_global_expert_indices=torch.from_numpy(identity)[None, :].repeat(
                args.num_moe_layers, 1
            ),
        )
        .numpy()
        .astype(np.int64)
    )

    eplb_pairs: list[np.ndarray] = []
    eplb_received: list[np.ndarray] = []
    for layer, routing in enumerate(routings):
        pairs, received = rank_loads(
            routing, origin, num_experts, world_size, new_phy2log[layer]
        )
        eplb_pairs.append(pairs)
        eplb_received.append(received)

    static = summarize(static_pairs, static_received)
    eplb = summarize(eplb_pairs, eplb_received)
    return {
        "config": {
            "num_experts": num_experts,
            "top_k": args.top_k,
            "world_size": world_size,
            "tokens_per_rank": args.tokens_per_rank,
            "num_moe_layers": args.num_moe_layers,
            "num_redundant_experts": args.num_redundant_experts,
            "skew": args.skew,
            "correlated": args.correlated,
            "seed": args.seed,
        },
        "static": static,
        "eplb": eplb,
        "improvement": {
            "pairs_layerwise_imbalance": (
                static["pairs_layerwise_imbalance"] / eplb["pairs_layerwise_imbalance"]
                if eplb["pairs_layerwise_imbalance"]
                else 0.0
            ),
            "received_layerwise_imbalance": (
                static["received_layerwise_imbalance"]
                / eplb["received_layerwise_imbalance"]
                if eplb["received_layerwise_imbalance"]
                else 0.0
            ),
            "pairs_rankwise_imbalance": (
                static["pairs_rankwise_imbalance"] / eplb["pairs_rankwise_imbalance"]
                if eplb["pairs_rankwise_imbalance"]
                else 0.0
            ),
            "received_rankwise_imbalance": (
                static["received_rankwise_imbalance"]
                / eplb["received_rankwise_imbalance"]
                if eplb["received_rankwise_imbalance"]
                else 0.0
            ),
            "moved_experts": int(np.count_nonzero(new_phy2log[0] != identity)),
        },
    }


def print_summary(result: dict[str, Any]) -> None:
    config = result["config"]
    print("EPLB load balance estimate")
    print(
        f"  experts={config['num_experts']} top_k={config['top_k']} "
        f"ranks={config['world_size']} tokens/rank={config['tokens_per_rank']} "
        f"layers={config['num_moe_layers']} skew={config['skew']} "
        f"correlated={config['correlated']}"
    )
    for name in ("static", "eplb"):
        data = result[name]
        print(f"  {name}:")
        print(f"    pairs/rank      {data['pairs_per_rank']}")
        print(f"    received/rank   {data['received_per_rank']}")
        print(
            f"    pairs imbalance     layerwise = "
            f"{data['pairs_layerwise_imbalance']:.3f}, "
            f"rankwise = {data['pairs_rankwise_imbalance']:.3f}"
        )
        print(
            f"    received imbalance layerwise = "
            f"{data['received_layerwise_imbalance']:.3f}, "
            f"rankwise = {data['received_rankwise_imbalance']:.3f}"
        )
    print(
        f"  EPLB gain: pairs layerwise "
        f"x{result['improvement']['pairs_layerwise_imbalance']:.3f}, "
        f"rankwise x{result['improvement']['pairs_rankwise_imbalance']:.3f}"
    )


def main() -> int:
    args = parse_args()
    result = analyze(args)
    print_summary(result)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
