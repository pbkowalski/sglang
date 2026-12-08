import pytest
import torch
import triton

from sglang.kernels.ops.moe.ep_moe_kernels import (
    _expert_rms_norm_inplace_kernel,
    _weighted_route_sum_kernel,
    expert_rmsnorm_weighted_sum,
)


@pytest.mark.parametrize("num_tokens", [1, 8, 32])
@pytest.mark.parametrize("hidden_size", [128, 8192])
def test_fused_ergo_finalizer_matches_two_kernel_path(num_tokens, hidden_size):
    torch.manual_seed(7)
    top_k = 8
    num_local_experts = 32
    eps = 1e-5
    rows = torch.randn(
        num_tokens,
        top_k,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    local_expert_ids = torch.randint(
        0,
        num_local_experts,
        (num_tokens, top_k),
        device="cuda",
        dtype=torch.int32,
    )
    local_expert_ids.flatten()[::3] = -1
    route_weights = torch.rand(
        num_tokens,
        top_k,
        device="cuda",
        dtype=torch.float32,
    )
    norm_scales = torch.randn(
        num_local_experts,
        hidden_size,
        device="cuda",
        dtype=torch.float32,
    )

    block_h = triton.next_power_of_2(hidden_size)
    num_warps = 16 if block_h >= 4096 else 8
    reference_rows = rows.clone()
    expected = torch.empty(
        num_tokens,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    _expert_rms_norm_inplace_kernel[(num_tokens * top_k,)](
        reference_rows,
        local_expert_ids,
        norm_scales,
        eps,
        hidden_size=hidden_size,
        num_local_experts=num_local_experts,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    _weighted_route_sum_kernel[(num_tokens,)](
        reference_rows,
        route_weights,
        expected,
        hidden_size=hidden_size,
        top_k=top_k,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )

    actual = expert_rmsnorm_weighted_sum(
        rows,
        local_expert_ids,
        route_weights,
        norm_scales,
        eps,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
