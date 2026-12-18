# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaProduct through SGLang's Triton Gated DeltaNet kernels."""

import torch
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_update,
)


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
    # ponytail: Steps run in series per sequence. Restore chunked FLA after
    # it passes the gfx950 three-update test across chunk boundaries.
    out = fused_recurrent_gated_delta_rule_update(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state_source=ssm_states,
        initial_state_indices=cache_indices,
        cu_seqlens=query_start_loc * updates,
        use_qk_l2norm_in_kernel=True,
    )
    invalid = (cache_indices < 0).repeat_interleave(
        query_start_loc.diff(), output_size=query.shape[0]
    )
    return out[0, updates - 1 :: updates].masked_fill(invalid[:, None, None], 0)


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


def gdp_verify_fla(
    query,
    key,
    value,
    log_decay,
    beta,
    ssm_states,
    cache_indices,
    scratch,
    scratch_rows,
    num_draft_tokens,
):
    """Keep one GDP snapshot per verified token without writing live state."""
    batch = query.shape[0] // num_draft_tokens
    valid = cache_indices[:batch] >= 0
    src = cache_indices[:batch].clamp_min(0).long()
    base = scratch_rows[:batch].long() * scratch.shape[1]
    flat = scratch.view(-1, *scratch.shape[2:])
    if batch == 0:
        return value.new_empty(0, *value.shape[2:])
    # ponytail: Run one recurrent launch per draft token. Add strided snapshots
    # to the FLA kernel if launches limit short verify windows.
    inputs = tuple(
        x.reshape(batch, num_draft_tokens, *x.shape[1:])
        for x in (query, key, value, log_decay, beta.reshape(query.shape[0], -1))
    )
    outputs = []
    for step in range(num_draft_tokens):
        dst = base + step
        flat[dst] = ssm_states[src] if step == 0 else flat[dst - 1]
        indices = torch.where(valid, dst, -1).to(torch.int32)
        outputs.append(gdp_decode_fla(*(x[:, step] for x in inputs), flat, indices))
    return torch.stack(outputs, dim=1).flatten(0, 1)
