import pytest
from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import _configs


def test_large_batch_workgroups_default(monkeypatch):
    monkeypatch.delenv("SGLANG_ERGO_EXPERT_WG_PER_CU", raising=False)
    assert _configs(32) == ((4, 1, True), (4, 1, True))


def test_large_batch_workgroups_override(monkeypatch):
    monkeypatch.setenv("SGLANG_ERGO_EXPERT_WG_PER_CU", "2")
    assert _configs(32) == ((4, 2, True), (4, 2, True))
    assert _configs(1) == ((1, 3, False), (2, 2, False))


@pytest.mark.parametrize("value", ["0", "5", "bad"])
def test_large_batch_workgroups_reject_invalid_values(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_EXPERT_WG_PER_CU", value)
    with pytest.raises(ValueError, match="must be an integer from 1 to 4"):
        _configs(32)
