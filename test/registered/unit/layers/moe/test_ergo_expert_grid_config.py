import pytest
from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import _configs


def test_large_batch_workgroups_default(monkeypatch):
    monkeypatch.delenv("SGLANG_ERGO_EXPERT_WG_PER_CU", raising=False)
    monkeypatch.delenv("SGLANG_ERGO_EXPERT_LARGE_CONFIG", raising=False)
    assert _configs(32) == ((4, 1, True), (4, 1, True))


def test_large_batch_workgroups_override(monkeypatch):
    monkeypatch.delenv("SGLANG_ERGO_EXPERT_LARGE_CONFIG", raising=False)
    monkeypatch.setenv("SGLANG_ERGO_EXPERT_WG_PER_CU", "2")
    assert _configs(32) == ((4, 2, True), (4, 2, True))
    assert _configs(1) == ((1, 3, False), (2, 2, False))


@pytest.mark.parametrize("value", ["0", "5", "bad"])
def test_large_batch_workgroups_reject_invalid_values(monkeypatch, value):
    monkeypatch.delenv("SGLANG_ERGO_EXPERT_LARGE_CONFIG", raising=False)
    monkeypatch.setenv("SGLANG_ERGO_EXPERT_WG_PER_CU", value)
    with pytest.raises(ValueError, match="must be an integer from 1 to 4"):
        _configs(32)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("wave2", ((2, 1, True), (2, 1, True))),
        ("split2", ((2, 2, False), (2, 2, False))),
    ],
)
def test_large_batch_layout_override(monkeypatch, value, expected):
    monkeypatch.setenv("SGLANG_ERGO_EXPERT_LARGE_CONFIG", value)
    assert _configs(32) == expected


def test_large_batch_layout_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("SGLANG_ERGO_EXPERT_LARGE_CONFIG", "bad")
    with pytest.raises(ValueError, match="must be wave4, wave2, or split2"):
        _configs(32)
