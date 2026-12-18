# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaProduct through SGLang's Triton Gated DeltaNet kernels."""

import torch

from sglang.kernels.ops.attention.fla.chunk import CHUNK_SIZE, chunk_gated_delta_rule
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_update,
)
from sglang.kernels.ops.attention.fla.utils import tensor_cache


def _expand_updates(query, key, value, log_decay, beta):
    # Adapted from vLLM's Mistral Large 5 AMD GDP implementation:
    # one decay before the first update, one query after the last.
    tokens, updates, heads, _ = key.shape
    beta = beta.reshape(tokens, updates, heads)
    if updates == 1:
        return query.unsqueeze(1), key, value, log_decay.unsqueeze(1), beta
    q = query.new_zeros(tokens, updates, *query.shape[1:])
    q[:, -1] = query
    g = log_decay.new_zeros(tokens, updates, heads)
    g[:, 0] = log_decay
    return q, key, value, g, beta


@tensor_cache
def _prefill_layout(query_start_loc: torch.Tensor, updates: int):
    # Cache the host read across all GDP layers in this eager forward.
    # Keep sequence IDs even when an empty row contributes no chunks.
    lengths = query_start_loc.diff().tolist()
    chunks = [
        (row, chunk)
        for row, length in enumerate(lengths)
        for chunk in range((length * updates + CHUNK_SIZE - 1) // CHUNK_SIZE)
    ]
    chunk_indices = torch.tensor(chunks, dtype=query_start_loc.dtype, device="cpu")
    return query_start_loc * updates, chunk_indices.reshape(-1, 2).to(
        query_start_loc.device
    )


def gdp_prefill_fla(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    """Run packed variable-length GDP and update the live [slot, H, V, K] pool."""
    updates = key.shape[1]
    if query.shape[0] == 0:
        return value.new_empty(0, *value.shape[2:])
    inputs = _expand_updates(query, key, value, log_decay, beta)
    q, k, v, g, beta = (x.flatten(0, 1).unsqueeze(0) for x in inputs)
    starts, chunks = _prefill_layout(query_start_loc, updates)
    out, _, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        cu_seqlens=starts,
        chunk_indices=chunks,
        use_qk_l2norm_in_kernel=True,
    )
    return out[0, updates - 1 :: updates].contiguous()


def gdp_decode_fla(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """Run one GDP token per row; the recurrent kernel stores the final state."""
    if query.shape[0] == 0:
        return value.new_empty(0, *value.shape[2:])
    q, k, v, g, beta = _expand_updates(query, key, value, log_decay, beta)
    out = fused_recurrent_gated_delta_rule_update(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state_source=ssm_states,
        initial_state_indices=cache_indices,
        use_qk_l2norm_in_kernel=True,
    )
    return out[:, -1].masked_fill(cache_indices[:, None, None] < 0, 0)
