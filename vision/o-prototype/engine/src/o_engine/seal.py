"""Seal gate — the circle as the fundamental trust mechanism.

The seal is the closed gesture that splits the session in two phases:

- **live** — everything is open, read tools available, nothing is written,
  nothing is irreversible. The phase of proposal and exploration.
- **sealed** — the contract is locked. Write tools (files, commands, processes)
  become available, but ONLY inside the seal bounds, and ONLY because the
  human explicitly consented by drawing the circle.

The gate can be undone at any moment (gesture, "annule le sceau", click outside
the circle) — the session falls back to live. Nothing is final until the human
wants it to be.

Example:

    >>> gate = SealGate()
    >>> gate.phase
    'live'
    >>> _ = gate.seal({"x": 0, "y": 0, "w": 200, "h": 150}, contained_entity_ids=["ent_a"])
    >>> gate.phase
    'sealed'
    >>> gate.can_write({"x": 100, "y": 100})
    True
    >>> gate.can_write({"x": 1000, "y": 1000})
    False
    >>> _ = gate.unseal()
    >>> gate.phase
    'live'
"""

from __future__ import annotations

import time
import uuid
from typing import Any


class SealGate:
    """Phase machine guarding read (live) and write (sealed + inside bounds) actions."""

    def __init__(self) -> None:
        self.phase: str = "live"
        self.active_seal: dict[str, Any] | None = None

    def seal(
        self, bounds: dict[str, float], contained_entity_ids: list[str] | None = None
    ) -> dict[str, Any]:
        """Draw the circle: enter sealed phase.

        Args:
            bounds: Bounding box of the gesture {"x", "y", "w", "h"}.
            contained_entity_ids: Entities inside the circle at seal time.

        Returns:
            The seal record.

        Raises:
            ValueError: if already sealed (a seal must be undone first).
        """
        if self.phase == "sealed":
            raise ValueError("already sealed — unseal before drawing a new circle")
        self.active_seal = {
            "id": f"seal_{uuid.uuid4().hex[:12]}",
            "sealed_at": int(time.time() * 1000),
            "bounds": dict(bounds),
            "contained_entity_ids": contained_entity_ids or [],
        }
        self.phase = "sealed"
        return self.active_seal

    def unseal(self) -> dict[str, Any] | None:
        """Undo the circle: fall back to live phase. Returns the removed seal."""
        removed = self.active_seal
        self.active_seal = None
        self.phase = "live"
        return removed

    def can_write(self, point: dict[str, float]) -> bool:
        """True only when sealed AND the action point lies inside the seal bounds.

        The circle is the door: no seal, no write. Seal present but target
        outside the circle — still no write.

        >>> gate = SealGate(); _ = gate.seal({"x": 0, "y": 0, "w": 100, "h": 100})
        >>> gate.can_write({"x": 50, "y": 50})
        True
        >>> gate.can_write({"x": 500, "y": 500})
        False
        """
        if self.phase != "sealed" or self.active_seal is None:
            return False
        b = self.active_seal["bounds"]
        return b["x"] <= point["x"] <= b["x"] + b["w"] and b["y"] <= point["y"] <= b["y"] + b["h"]

    def inside(self, point: dict[str, float]) -> bool:
        """Whether a point lies inside the active seal (if any)."""
        if self.active_seal is None:
            return False
        b = self.active_seal["bounds"]
        return b["x"] <= point["x"] <= b["x"] + b["w"] and b["y"] <= point["y"] <= b["y"] + b["h"]

    def require_sealed(self) -> None:
        """Raise PermissionError unless sealed (used by write tools)."""
        if self.phase != "sealed":
            raise PermissionError("write blocked: the circle has not been drawn")

    def require_inside(self, point: dict[str, float]) -> None:
        """Raise PermissionError unless sealed and point inside the circle."""
        self.require_sealed()
        if not self.inside(point):
            raise PermissionError("write blocked: outside the circle bounds")
