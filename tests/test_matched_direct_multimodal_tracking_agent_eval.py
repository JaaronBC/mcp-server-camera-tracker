from __future__ import annotations

from pathlib import Path

from scripts.matched_direct_multimodal_tracking_agent_eval import AttemptLedger


def _ledger(tmp_path: Path, max_attempts: int = 48) -> AttemptLedger:
    state = tmp_path / "ledger_state.json"
    lock = tmp_path / "ledger_state.lock"
    return AttemptLedger(state, lock, max_attempts=max_attempts)


def test_completed_attempt_cannot_repeat(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    reserved = ledger.reserve("model|scenario|1")
    assert reserved["allowed"] is True

    ledger.complete("model|scenario|1", {"ok": True})
    second = ledger.reserve("model|scenario|1")

    assert second["allowed"] is False
    assert second["reason"] == "already_completed"


def test_49th_attempt_rejected_pre_dispatch(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, max_attempts=48)
    for index in range(1, 49):
        key = f"k{index}"
        reserved = ledger.reserve(key)
        assert reserved["allowed"] is True
        ledger.complete(key, {"index": index})

    blocked = ledger.reserve("k49")
    assert blocked["allowed"] is False
    assert blocked["reason"] == "attempt_ceiling_reached"


def test_ledger_persists_across_instances(tmp_path: Path) -> None:
    first = _ledger(tmp_path)
    assert first.reserve("a|b|1")["allowed"] is True
    first.complete("a|b|1", {"ok": True})

    second = _ledger(tmp_path)
    existing = second.get("a|b|1")
    assert isinstance(existing, dict)
    assert existing.get("status") == "completed"
    assert isinstance(existing.get("result"), dict)
