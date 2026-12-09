import pytest

from sglang.srt.models.ergo_lowb_run import _front_ahead


@pytest.mark.parametrize(("value", "expected"), [(None, 2), ("0", 0), ("1", 1), ("2", 2)])
def test_front_ahead(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SGLANG_ERGO_FRONT_AHEAD", raising=False)
    else:
        monkeypatch.setenv("SGLANG_ERGO_FRONT_AHEAD", value)
    assert _front_ahead() == expected


@pytest.mark.parametrize("value", ["x", "-1", "3"])
def test_front_ahead_rejects_invalid_value(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_FRONT_AHEAD", value)
    with pytest.raises(ValueError, match="must be 0, 1, or 2"):
        _front_ahead()
