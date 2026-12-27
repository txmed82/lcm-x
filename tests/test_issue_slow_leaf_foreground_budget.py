"""A slow summary call on a large leaf gets the host's own idle allowance, not the 120 s default.

The Hermes host raises its compression idle window to the auxiliary timeout floor (300 s), so a
summary route may legitimately stream for more than two minutes on a big hidden leaf. The
foreground threshold sweep defaulted to a 120 s hard window, cut that first leaf at the budget
deadline with zero leaves stored, and reported the stop as no progress (the same route was then
recorded as hung and its circuit opened for 300 s). With no explicit foreground bound the sweep
now takes the host's resolved cap instead of the legacy 120 s default.
"""
from __future__ import annotations

import logging
import re
import time

import pytest

import hermes_lcm.escalation as escalation
import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.timing_helpers import earlier_heap_frozen

PAD = " alpha beta gamma delta" * 30
SUMMARY = "Earlier turns.\nExpand for details about: turns"
STOP_LINE = re.compile(r"LCM compaction stop: reason=(\S+) leaves=(\d+) progress=\S+")


@pytest.fixture(autouse=True)
def _pin_lcm_char_counter(monkeypatch):
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: 0 if not text else (
        tokens._fallback_token_estimate(text) if isinstance(text, str) else len(text) // 4 + 1))


class _Clock:
    def __init__(self):
        self._real = time.monotonic
        self.offset = 0.0

    def __call__(self) -> float:
        return self._real() + self.offset


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(time, "monotonic", fake)
    with earlier_heap_frozen():
        yield fake


def _engine(tmp_path, **config) -> LCMEngine:
    settings = {"large_output_externalization_enabled": False,
                "large_output_active_replay_stubbing_enabled": False, "temporal_rollups_enabled": False,
                "fresh_tail_count": 2, "leaf_chunk_tokens": 400, "context_threshold": 0.001,
                "threshold_full_sweep_enabled": True, "max_assembly_tokens": 100_000, "l3_truncate_tokens": 2,
                "condensation_fanin": 2, "database_path": str(tmp_path / "lcm.db"),
                "summary_timeout_ms": 300_000, **config}
    engine = LCMEngine(config=LCMConfig(**settings))
    engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
    return engine


def _turn(tag: str, ts: float) -> list[dict]:
    return [{"role": "user", "content": f"[{tag}] user turn{PAD}", "timestamp": ts},
            {"role": "assistant", "content": f"reply to {tag}{PAD}"}]


def _view(turns: int = 12) -> list[dict]:
    return [{"role": "system", "content": "system prompt"},
            *[row for i in range(turns) for row in _turn(f"T{i}", 10.0 * (i + 1))]]


def _slow_provider(monkeypatch, clock, takes: float) -> list:
    calls = []

    def provider(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        calls.append(timeout)
        if timeout is not None and takes > timeout:
            clock.offset += timeout
            raise TimeoutError("provider timed out")
        clock.offset += takes
        return SUMMARY
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    return calls


def test_summary_timeout_default_follows_hermes_compression_floor(tmp_path, monkeypatch):
    """Hermes floors auxiliary.compression.timeout at 300 s; a raw 120 s config value must not
    make the LCM summary call expire before the host window it runs inside."""
    from hermes_lcm import config as lcm_config

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("auxiliary:\n  compression:\n    timeout: 120\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    timeout_ms, source = lcm_config._hermes_auxiliary_compression_timeout_ms_with_source(120_000, env={"HERMES_HOME": str(home)})
    assert timeout_ms >= 300_000, f"Hermes floor ignored: {timeout_ms} ms ({source})"
    assert "auxiliary.compression.timeout" in source


def test_summary_timeout_placeholder_value_falls_back_to_the_floor(tmp_path, monkeypatch):
    """An unexpanded ${...} YAML value is unreadable here; Hermes still applies its floor."""
    from hermes_lcm import config as lcm_config

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text('auxiliary:\n  compression:\n    timeout: "${AUX}"\n')
    monkeypatch.setenv("HERMES_HOME", str(home))
    timeout_ms, source = lcm_config._hermes_auxiliary_compression_timeout_ms_with_source(120_000, env={"HERMES_HOME": str(home)})
    assert timeout_ms == 300_000, (timeout_ms, source)
    assert "auxiliary.compression.timeout" in source


@pytest.mark.parametrize("configured", [None, 0.0])
def test_slow_leaf_uses_the_host_idle_allowance_when_no_foreground_bound_is_set(tmp_path, clock, monkeypatch, caplog, configured):
    engine = _engine(tmp_path, hermes_context_timeout_seconds=300.0,
                     **({} if configured is None else {"foreground_hard_seconds": configured}))
    calls = _slow_provider(monkeypatch, clock, takes=150.0)
    view = _view()
    engine.ingest(view)
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        engine.compress(view, current_tokens=engine.threshold_tokens + 1)
    stop = [STOP_LINE.search(r.getMessage()) for r in caplog.records if STOP_LINE.search(r.getMessage())]
    assert stop, "no compaction stop line"
    reason, leaves = stop[-1].group(1), int(stop[-1].group(2))
    assert leaves >= 1, f"a 150 s summary call inside the host's 300 s window stored no leaf: {stop[-1].group(0)}"
    assert reason in ("soft_target_reached", "time_budget_exhausted", "compacted"), reason
    # The call was admitted with more than the legacy 120 s default window.
    assert calls and calls[0] > 110.0


def test_an_explicit_foreground_bound_still_caps_the_call(tmp_path, clock, monkeypatch, caplog):
    engine = _engine(tmp_path, hermes_context_timeout_seconds=300.0, foreground_hard_seconds=120.0)
    _slow_provider(monkeypatch, clock, takes=150.0)
    view = _view()
    engine.ingest(view)
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        engine.compress(view, current_tokens=engine.threshold_tokens + 1)
    stop = [STOP_LINE.search(r.getMessage()) for r in caplog.records if STOP_LINE.search(r.getMessage())]
    assert stop and int(stop[-1].group(2)) == 0, "an explicit 120 s foreground bound must still bound the call"



def test_summary_timeout_default_floor_applies_when_the_aux_key_is_absent(tmp_path):
    """No auxiliary.compression.timeout key: Hermes's built-in aux default is floored at 300 s too."""
    from hermes_lcm import config as lcm_config

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("model: {}\n")
    timeout_ms, source = lcm_config._hermes_auxiliary_compression_timeout_ms_with_source(
        120_000, env={"HERMES_HOME": str(home)})
    assert timeout_ms == 300_000, (timeout_ms, source)
    assert source == "hermes_floor:auxiliary.compression.timeout"


def test_summary_timeout_non_finite_aux_value_falls_back_to_the_floor(tmp_path):
    from hermes_lcm import config as lcm_config

    for raw in ("nan", "inf"):
        home = tmp_path / f"home-{raw}"
        home.mkdir()
        (home / "config.yaml").write_text(f"auxiliary:\n  compression:\n    timeout: {raw}\n")
        timeout_ms, source = lcm_config._hermes_auxiliary_compression_timeout_ms_with_source(
            120_000, env={"HERMES_HOME": str(home)})
        assert timeout_ms == 300_000, (raw, timeout_ms, source)
        assert source.startswith("hermes_floor")


def test_an_unset_bound_under_an_infinite_host_idle_stays_finite(tmp_path):
    import math

    engine = _engine(tmp_path, hermes_context_timeout_seconds=float("inf"))
    budget = engine._new_foreground_budget()
    assert math.isfinite(budget.hard) and budget.hard == 120.0, budget.hard


def test_an_invalid_explicit_bound_keeps_the_120_fallback(tmp_path):
    for bad in (-5.0, float("nan"), float("inf")):
        engine = _engine(tmp_path, hermes_context_timeout_seconds=300.0, foreground_hard_seconds=bad)
        budget = engine._new_foreground_budget()
        assert budget.hard == 120.0, (bad, budget.hard)


def test_a_bool_foreground_bound_is_not_a_numeric_bound():
    from types import SimpleNamespace

    from hermes_lcm.compaction import explicit_foreground_hard

    assert explicit_foreground_hard(SimpleNamespace(foreground_hard_seconds=True)) == (True, None)
    assert explicit_foreground_hard(SimpleNamespace(foreground_hard_seconds=None)) == (False, None)
    assert explicit_foreground_hard(SimpleNamespace(foreground_hard_seconds=0.0)) == (False, None)
    assert explicit_foreground_hard(SimpleNamespace(foreground_hard_seconds=90.0)) == (True, 90.0)


def test_a_host_clamped_window_is_not_a_default_window_for_depth_catchup(tmp_path):
    engine = _engine(tmp_path, hermes_context_timeout_seconds=100.0)
    budget = engine._new_foreground_budget()
    assert (budget.soft, budget.hard) == (60.0, 70.0)
    assert engine._is_default_catchup_window(budget) is False
    raised_engine = _engine(tmp_path / "raised", hermes_context_timeout_seconds=300.0)
    raised = raised_engine._new_foreground_budget()
    assert raised.hard == 270.0 and raised_engine._is_default_catchup_window(raised) is True
