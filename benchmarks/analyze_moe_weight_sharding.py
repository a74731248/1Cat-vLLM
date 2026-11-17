#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Report how the weights of an MoE model are split across an EP group.

Expert parallelism shards the routed expert weights over the ranks of the
EP group and replicates everything else. The script reads the safetensors
header of a checkpoint and reports the size of every weight group, so that
it can be checked whether a model fits into the memory of one device with
a given expert parallel size.

Example:
    .venv/bin/python benchmarks/analyze_moe_weight_sharding.py \
        --model /path/to/Qwen3.6-35B-A3B-AWQ --ep-sizes 1 2 4 8
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
from pathlib import Path
from typing import Any

_GIB = 1024**3


def _shard_sizes(model_dir: Path) -> dict[str, int]:
    """Return the byte size of every tensor of the checkpoint."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        shards = sorted(p.name for p in model_dir.glob("*.safetensors"))

    sizes: dict[str, int] = {}
    for shard in shards:
        path = model_dir / shard
        with path.open("rb") as handle:
            header_size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_size))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            sizes[name] = entry["data_offsets"][1] - entry["data_offsets"][0]
    return sizes


def _group_of(name: str) -> str:
    """Return the weight group of a tensor name."""
    is_expert_proj = any(proj in name for proj in ("gate_proj", "up_proj", "down_proj"))
    if ".experts." in name and is_expert_proj:
        return "routed_expert"
    if "shared_expert" in name:
        return "shared_expert"
    if "embed_tokens" in name or "lm_head" in name:
        return "embeddings"
    if "visual" in name or "vision" in name:
        return "vision"
    return "attention_mlp"


def analyze(model_dir: Path, ep_sizes: list[int]) -> dict[str, Any]:
    """Group the checkpoint weights and estimate the memory per EP rank."""
    sizes = _shard_sizes(model_dir)
    groups: collections.Counter = collections.Counter()
    for name, size in sizes.items():
        groups[_group_of(name)] += size

    total = sum(groups.values())
    routed = groups["routed_expert"]
    replicated = total - routed

    per_rank = []
    for ep_size in ep_sizes:
        per_rank.append(
            {
                "ep_size": ep_size,
                "routed_expert_per_rank_gib": routed / ep_size / _GIB,
                "replicated_per_rank_gib": replicated / _GIB,
                "total_per_rank_gib": (routed / ep_size + replicated) / _GIB,
            }
        )

    return {
        "model": str(model_dir),
        "checkpoint_gib": total / _GIB,
        "groups_gib": {name: size / _GIB for name, size in groups.most_common()},
        "groups_share": {name: size / total for name, size in groups.most_common()},
        "routed_expert_gib": routed / _GIB,
        "replicated_gib": replicated / _GIB,
        "per_rank": per_rank,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path of the checkpoint.")
    parser.add_argument("--ep-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--output-json")
    args = parser.parse_args()

    model_dir = Path(args.model)
    if not model_dir.is_dir():
        parser.error(f"{model_dir} is not a directory")
    if any(ep < 1 for ep in args.ep_sizes):
        parser.error("--ep-sizes values must be positive")
    return args


def main() -> int:
    args = parse_args()
    result = analyze(Path(args.model), args.ep_sizes)

    print(f"checkpoint: {result['checkpoint_gib']:.2f} GiB")
    for name, size in result["groups_gib"].items():
        share = result["groups_share"][name] * 100
        print(f"  {name:16s} {size:8.3f} GiB   {share:5.1f}%")

    print("\nweights per EP rank:")
    for entry in result["per_rank"]:
        print(
            f"  EP={entry['ep_size']:<3d} "
            f"routed {entry['routed_expert_per_rank_gib']:7.3f} GiB + "
            f"replicated {entry['replicated_per_rank_gib']:6.3f} GiB = "
            f"{entry['total_per_rank_gib']:7.3f} GiB"
        )

    if args.output_json:
        output = Path(args.output_json)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nresults written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
