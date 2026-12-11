import pytest

from sglang.srt.models.ergo_lowb_run import (
    MEMREALTIME_MS_PER_TICK,
    _percentile,
    _stage_profile_limit,
    _stage_profile_selected,
)


@pytest.mark.parametrize(("value", "expected"), [(None, 4), ("1", 1), ("8", 8)])
def test_stage_profile_limit(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SGLANG_ERGO_STAGE_PROFILE_LIMIT", raising=False)
    else:
        monkeypatch.setenv("SGLANG_ERGO_STAGE_PROFILE_LIMIT", value)
    assert _stage_profile_limit() == expected


@pytest.mark.parametrize("value", ["x", "0", "-1"])
def test_stage_profile_limit_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_STAGE_PROFILE_LIMIT", value)
    with pytest.raises(ValueError, match="must be a positive integer"):
        _stage_profile_limit()


def test_percentile_uses_nearest_rank():
    assert _percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 3.0
    assert _percentile([4.0, 1.0, 3.0, 2.0], 0.9) == 4.0


def test_stage_profile_uses_the_100_mhz_clock():
    assert 100_000 * MEMREALTIME_MS_PER_TICK == 1


def test_stage_profile_repeats_two_layers():
    selected = []
    counts = {}
    assert _stage_profile_selected(1, selected, counts, 2)
    counts[1] = 1
    assert _stage_profile_selected(1, selected, counts, 2)
    counts[1] = 2
    assert not _stage_profile_selected(1, selected, counts, 2)
    assert _stage_profile_selected(2, selected, counts, 2)
    assert not _stage_profile_selected(3, selected, counts, 2)
