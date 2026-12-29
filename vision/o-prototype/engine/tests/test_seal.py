"""Tests for the seal gate — the circle, the fundamental trust mechanism."""

import pytest

from o_engine.seal import SealGate


def test_starts_live():
    """A session opens in live phase: everything open, nothing written."""
    gate = SealGate()
    assert gate.phase == "live"
    assert gate.active_seal is None


def test_seal_enters_sealed_phase():
    """Drawing the circle locks the contract."""
    gate = SealGate()
    seal = gate.seal({"x": 0, "y": 0, "w": 200, "h": 150}, contained_entity_ids=["ent_a"])
    assert gate.phase == "sealed"
    assert seal["id"].startswith("seal_")
    assert seal["contained_entity_ids"] == ["ent_a"]


def test_write_blocked_without_seal():
    """No seal, no write — even if the point is anywhere."""
    gate = SealGate()
    assert not gate.can_write({"x": 0, "y": 0})
    with pytest.raises(PermissionError):
        gate.require_sealed()


def test_write_allowed_inside_circle_only():
    """Write tools work inside the seal bounds, never outside."""
    gate = SealGate()
    gate.seal({"x": 0, "y": 0, "w": 100, "h": 100})
    assert gate.can_write({"x": 50, "y": 50})
    assert not gate.can_write({"x": 500, "y": 500})
    gate.require_inside({"x": 10, "y": 10})
    with pytest.raises(PermissionError):
        gate.require_inside({"x": 200, "y": 200})


def test_unseal_returns_to_live():
    """The seal can always be undone: nothing is final."""
    gate = SealGate()
    gate.seal({"x": 0, "y": 0, "w": 10, "h": 10})
    removed = gate.unseal()
    assert gate.phase == "live"
    assert gate.active_seal is None
    assert removed is not None
    # and we can seal again
    gate.seal({"x": 0, "y": 0, "w": 10, "h": 10})
    assert gate.phase == "sealed"


def test_double_seal_rejected():
    """A seal must be undone before a new circle can be drawn."""
    gate = SealGate()
    gate.seal({"x": 0, "y": 0, "w": 10, "h": 10})
    with pytest.raises(ValueError):
        gate.seal({"x": 5, "y": 5, "w": 10, "h": 10})
