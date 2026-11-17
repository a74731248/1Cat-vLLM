# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of the SM70 AWQ MoE handling of distributed experts.

The single-token fast paths of the SM70 AWQ MoE kernels index the local
expert weights with the expert id of the route and ignore the expert map.
With expert parallelism the route ids are global, so a single routed row has
to run through the regular path instead.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.awq_sm70_moe import (
    _expand_single_token_for_expert_map,
)


def _make_inputs(num_tokens: int, top_k: int, hidden_size: int = 8):
    generator = torch.Generator().manual_seed(1234)
    hidden = torch.randn(
        num_tokens, hidden_size, generator=generator, dtype=torch.float16
    )
    weights = torch.rand(num_tokens, top_k, generator=generator, dtype=torch.float32)
    ids = torch.randint(
        0, 256, (num_tokens, top_k), generator=generator, dtype=torch.int32
    )
    return hidden, weights, ids


def test_single_token_is_not_duplicated_without_expert_map():
    hidden, weights, ids = _make_inputs(1, 8)
    layer = SimpleNamespace(expert_map=None)

    out_hidden, out_weights, out_ids, duplicated = (
        _expand_single_token_for_expert_map(layer, hidden, weights, ids)
    )

    assert duplicated is False
    assert out_hidden.shape == (1, 8)
    assert out_weights.shape == (1, 8)
    assert out_ids.shape == (1, 8)


def test_single_token_is_duplicated_with_expert_map():
    hidden, weights, ids = _make_inputs(1, 8)
    layer = SimpleNamespace(expert_map=torch.arange(256, dtype=torch.int32))

    out_hidden, out_weights, out_ids, duplicated = (
        _expand_single_token_for_expert_map(layer, hidden, weights, ids)
    )

    assert duplicated is True
    assert out_hidden.shape == (2, 8)
    assert out_weights.shape == (2, 8)
    assert out_ids.shape == (2, 8)
    assert torch.equal(out_hidden[0], out_hidden[1])
    assert torch.equal(out_weights[0], out_weights[1])
    assert torch.equal(out_ids[0], out_ids[1])


@pytest.mark.parametrize("num_tokens", [2, 5])
def test_multiple_tokens_are_not_duplicated(num_tokens: int):
    hidden, weights, ids = _make_inputs(num_tokens, 8)
    layer = SimpleNamespace(expert_map=torch.arange(256, dtype=torch.int32))

    out_hidden, out_weights, out_ids, duplicated = (
        _expand_single_token_for_expert_map(layer, hidden, weights, ids)
    )

    assert duplicated is False
    assert out_hidden.shape == (num_tokens, 8)
    assert out_weights.shape == (num_tokens, 8)
    assert out_ids.shape == (num_tokens, 8)
