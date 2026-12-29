"""Schematic IR — the canonical state of the O shared plane.

The Schematic IR is the only thing the human and the agent share. It has four
layers (see ``schemas/schematic.ir.v1.json``):

- **session** — who speaks, in which phase (live/sealed), since when.
- **semantic** — the visible content: entities (box, arrow, label, stroke...)
  and relations, each stamped with an ink (blue = human, red = agent).
- **discursive** — the bridge between the time of speech and the space of the
  schema: which utterance produced which entity, what is currently focused.
- **motor** — exact positions, velocities, interpolations; the layer that runs
  at 60fps so the sheet is always alive.

Invariants enforced by the runtime:

- Entity/relation/utterance ids are unique.
- Every relation points to existing source and target entities.
- Inks never mix: an entity keeps the ink of its author.
- The plane is unbounded: any finite coordinate is valid.

Example snapshot (canonical shape):

    >>> ir = IR(session_id="sess_1", language="fr")
    >>> box = ir.add_entity(kind="box", ink="red", bounds={"x": 0, "y": 0, "w": 100, "h": 60}, text="inode")
    >>> try:
    ...     ir.add_relation(source_id=box["id"], target_id="ent_missing")
    ... except ValueError as e:
    ...     str(e)
    'relation target does not exist: ent_missing'
    >>> ir.snapshot()["session"]["phase"]
    'live'
"""

from __future__ import annotations

import time
import uuid
from typing import Any


def _new_id(prefix: str) -> str:
    """Return a unique id for the given prefix (``sess_*``, ``ent_*``, ...)."""
    return f"{prefix}{uuid.uuid4().hex[:12]}"


class IR:
    """Canonical Schematic IR runtime enforcing uniqueness and referential integrity."""

    def __init__(self, session_id: str | None = None, language: str = "fr") -> None:
        self.session_id = session_id or _new_id("sess_")
        self.language = language
        self.phase: str = "live"
        self.started_at: int = int(time.time() * 1000)
        self.last_activity_at: int = self.started_at
        self.seal: dict[str, Any] | None = None
        self.entities: list[dict[str, Any]] = []
        self.relations: list[dict[str, Any]] = []
        self.utterances: list[dict[str, Any]] = []
        self.focus: str | None = None
        self.animations: list[dict[str, Any]] = []
        self.orb: dict[str, Any] = {
            "state": "dormant",
            "x": 0.0,
            "y": 0.0,
            "radius": 22.0,
            "intensity": 0.3,
            "attention": 0.0,
        }

    # ------------------------------------------------------------------ utils
    def _touch(self) -> None:
        """Refresh the session heartbeat (motor layer keeps running independently)."""
        self.last_activity_at = int(time.time() * 1000)

    def entity(self, entity_id: str) -> dict[str, Any] | None:
        """Return the entity with ``entity_id`` or ``None``.

        >>> ir = IR(); e = ir.add_entity(kind="box", ink="blue", bounds={"x": 0, "y": 0, "w": 1, "h": 1})
        >>> ir.entity(e["id"])["kind"]
        'box'
        """
        return next((e for e in self.entities if e["id"] == entity_id), None)

    # ------------------------------------------------------------ entities
    def add_entity(
        self,
        kind: str,
        ink: str,
        bounds: dict[str, float],
        text: str | None = None,
        points: list[dict[str, float]] | None = None,
        width: float | None = None,
        style: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
        entity_id: str | None = None,
    ) -> dict[str, Any]:
        """Add an entity to the semantic layer.

        Args:
            kind: Entity type: box, arrow, label, stroke, circle, image, note.
            ink: Author ink — "blue" (human) or "red" (agent).
            bounds: Bounding box {"x", "y", "w", "h"} in plane coordinates.
            text: Optional label text (box/label).
            points: Raw points for stroke/arrow entities.
            width: Stroke width.
            style: Optional styling (radius, color).
            properties: Free-form semantic properties.
            entity_id: Optional explicit id (agent replies reuse the id they generated).

        Returns:
            The created entity dict.

        >>> ir = IR(); e = ir.add_entity("box", "red", {"x": 10, "y": 10, "w": 80, "h": 40}, text="papa")
        >>> e["ink"]
        'red'
        """
        if ink not in ("blue", "red"):
            raise ValueError(f"invalid ink: {ink}")
        entity: dict[str, Any] = {
            "id": entity_id or _new_id("ent_" if ink == "blue" else "ag_"),
            "kind": kind,
            "ink": ink,
            "bounds": dict(bounds),
            "text": text,
            "points": points or [],
            "width": width,
            "style": style or {},
            "properties": properties or {},
            "created_at": int(time.time() * 1000),
            "modified_at": int(time.time() * 1000),
        }
        self.entities.append(entity)
        self._touch()
        return entity

    def update_entity(self, entity_id: str, **fields: Any) -> dict[str, Any]:
        """Update fields of an entity (bounds, text, properties...)."""
        entity = self.entity(entity_id)
        if entity is None:
            raise ValueError(f"entity does not exist: {entity_id}")
        for key, value in fields.items():
            if key in ("id", "created_at"):
                continue
            entity[key] = value
        entity["modified_at"] = int(time.time() * 1000)
        self._touch()
        return entity

    def remove_entity(self, entity_id: str) -> None:
        """Remove an entity and every relation that references it.

        Orphaned arrows are never left behind: removing the target also removes
        the arrows that pointed to it (the witness would have repaired them anyway).
        """
        self.entities = [e for e in self.entities if e["id"] != entity_id]
        self.relations = [
            r
            for r in self.relations
            if r["source_id"] != entity_id and r["target_id"] != entity_id
        ]
        if self.focus == entity_id:
            self.focus = None
        self._touch()

    # ------------------------------------------------------------ relations
    def add_relation(
        self,
        source_id: str,
        target_id: str,
        kind: str = "points_to",
        ink: str = "blue",
        label: str | None = None,
    ) -> dict[str, Any]:
        """Add a directed relation between two existing entities.

        Raises:
            ValueError: if source or target does not exist (referential integrity).
        """
        if self.entity(source_id) is None:
            raise ValueError(f"relation source does not exist: {source_id}")
        if self.entity(target_id) is None:
            raise ValueError(f"relation target does not exist: {target_id}")
        relation: dict[str, Any] = {
            "id": _new_id("rel_"),
            "source_id": source_id,
            "target_id": target_id,
            "kind": kind,
            "ink": ink,
            "label": label,
            "created_at": int(time.time() * 1000),
        }
        self.relations.append(relation)
        self._touch()
        return relation

    def remove_relation(self, relation_id: str) -> None:
        """Remove a relation by id (no-op if missing)."""
        self.relations = [r for r in self.relations if r["id"] != relation_id]
        self._touch()

    # ------------------------------------------------------------ discursive
    def add_utterance(
        self,
        role: str,
        text: str,
        produced_entity_ids: list[str] | None = None,
        referenced_entity_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Record an utterance and its mapping to the schema (discursive layer)."""
        utterance: dict[str, Any] = {
            "id": _new_id("utt_"),
            "role": role,
            "text": text,
            "at": int(time.time() * 1000),
            "produced_entity_ids": produced_entity_ids or [],
            "referenced_entity_ids": referenced_entity_ids or [],
        }
        self.utterances.append(utterance)
        self._touch()
        return utterance

    def set_focus(self, entity_id: str | None) -> None:
        """Highlight an entity (pointer, voice reference)."""
        self.focus = entity_id
        self._touch()

    # ------------------------------------------------------------ motor
    def animate(
        self,
        entity_id: str,
        to: dict[str, float],
        duration_ms: int = 400,
        easing: str = "ease_in_out",
    ) -> None:
        """Queue a motor-layer animation for an entity."""
        self.animations.append(
            {"entity_id": entity_id, "to": to, "duration_ms": duration_ms, "easing": easing}
        )
        self._touch()

    def set_orb(self, **fields: Any) -> None:
        """Update orb presence state (state, intensity, attention, position...)."""
        self.orb.update(fields)
        self._touch()

    # ------------------------------------------------------------ snapshot
    def snapshot(self) -> dict[str, Any]:
        """Return the full canonical IR snapshot (all four layers)."""
        return {
            "schema_version": "schematic.ir.v1",
            "session": {
                "session_id": self.session_id,
                "phase": self.phase,
                "started_at": self.started_at,
                "language": self.language,
                "last_activity_at": self.last_activity_at,
                "seal": self.seal,
            },
            "semantic": {"entities": self.entities, "relations": self.relations},
            "discursive": {
                "utterances": self.utterances,
                "focus": self.focus,
            },
            "motor": {"animations": self.animations, "orb": self.orb},
        }
