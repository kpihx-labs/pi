"""Witness — the visual consciousness of O.

Every generator we know produces an image and delivers it. They do not look at
what they made. They are blind people drawing. O is different.

After every modification of the plane — human spoke, drew, or the agent
answered — the system examines its own work. It looks at the entities it
created, their positions, their relations. It checks:

- boxes do not overlap (otherwise they become unreadable)
- every arrow points to an entity that exists (otherwise the relation is broken)
- arrows are correctly oriented (an arrow that rises instead of descending is
  likely an error)
- labels do not overflow their containers
- the layout is readable

If it finds a problem, it repairs it: it separates overlapping boxes, deletes
orphan relations, resizes labels. Then it looks again. Then it sends a report:
"I looked at what I drew. I saw an overlap problem. I repaired it. The visual
quality score is 0.98."

The human never receives a schema the agent has not looked at.

Example:

    >>> ir = IR()
    >>> a = ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 100, "h": 50})
    >>> b = ir.add_entity("box", "red", {"x": 50, "y": 10, "w": 100, "h": 50})  # overlaps a
    >>> w = Witness()
    >>> report = w.inspect(ir)
    >>> report.aware
    True
    >>> any("overlap" in i["kind"] for i in report.issues)
    True
    >>> report.repairs  # the witness actually separates the boxes
    [...]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .ir import IR

EPS = 1e-6


@dataclass
class WitnessIssue:
    """A problem the witness detected on the plane."""

    kind: str  # overlap | orphan | orientation | overflow | readability
    entity_id: str
    severity: float  # 0..1
    detail: str = ""
    pair_id: str | None = None  # second entity involved (overlap pairs)


@dataclass
class WitnessReport:
    """The consciousness report sent to the human after inspection."""

    aware: bool
    score: float
    issues: list[dict[str, Any]] = field(default_factory=list)
    repairs: list[dict[str, Any]] = field(default_factory=list)
    narrative: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report for the WebSocket ``consciousness.report`` message."""
        return {
            "aware": self.aware,
            "score": round(self.score, 3),
            "issues": self.issues,
            "repairs": self.repairs,
            "narrative": self.narrative,
        }


def _overlap(a: dict[str, float], b: dict[str, float]) -> float:
    """Return the normalized overlap area between two bounding boxes (0..1).

    >>> _overlap({"x": 0, "y": 0, "w": 10, "h": 10}, {"x": 5, "y": 5, "w": 10, "h": 10})
    0.25
    >>> _overlap({"x": 0, "y": 0, "w": 10, "h": 10}, {"x": 20, "y": 0, "w": 10, "h": 10})
    0.0
    """
    ix = max(0.0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
    iy = max(0.0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
    inter = ix * iy
    if inter <= EPS:
        return 0.0
    a_area = max(a["w"] * a["h"], EPS)
    b_area = max(b["w"] * b["h"], EPS)
    return inter / min(a_area, b_area)


class Witness:
    """Inspects the plane after modifications, repairs issues, reports the score.

    The witness never changes the ink or the semantic content of an entity — it
    only repairs spatial problems (positions, sizes, dead relations). The score
    is a continuous quality measure in [0, 1].
    """

    def __init__(self, max_overlap: float = 0.15, padding: float = 12.0) -> None:
        self.max_overlap = max_overlap
        self.padding = padding

    # ------------------------------------------------------------- inspection
    def inspect(self, ir: IR) -> WitnessReport:
        """Full pass: audit -> repair -> re-audit -> score.

        Args:
            ir: The live Schematic IR to inspect.

        Returns:
            A WitnessReport with the detected issues, the applied repairs and
            the final visual quality score.
        """
        issues = self._audit(ir)
        repairs = self._repair(ir, issues)
        # Re-audit after repair: the human never sees a schema we did not re-look at.
        remaining = self._audit(ir)
        score = self._score(ir, remaining)
        aware = True
        narrative = self._narrative(issues, repairs, score)
        return WitnessReport(
            aware=aware,
            score=score,
            issues=[i.__dict__ for i in issues],
            repairs=repairs,
            narrative=narrative,
        )

    # --------------------------------------------------------------- internal
    def _audit(self, ir: IR) -> list[WitnessIssue]:
        issues: list[WitnessIssue] = []

        # 1. Orphan relations — arrows pointing to nothing.
        existing = {e["id"] for e in ir.entities}
        for rel in ir.relations:
            if rel["source_id"] not in existing:
                issues.append(
                    WitnessIssue("orphan", rel["id"], 0.9, f"relation source missing: {rel['source_id']}")
                )
            if rel["target_id"] not in existing:
                issues.append(
                    WitnessIssue("orphan", rel["id"], 0.9, f"relation target missing: {rel['target_id']}")
                )

        # 2. Overlaps between boxes/labels — unreadable pairs.
        solids = [e for e in ir.entities if e["kind"] in ("box", "label", "image", "circle")]
        for i, a in enumerate(solids):
            for b in solids[i + 1 :]:
                if a["ink"] != b["ink"]:
                    continue  # blue and red may cross; same ink must not pile up
                ov = _overlap(a["bounds"], b["bounds"])
                if ov > self.max_overlap:
                    issues.append(
                        WitnessIssue("overlap", a["id"], ov, f"{a['id']} overlaps {b['id']}", b["id"])
                    )

        # 3. Arrow orientation — a relation arrow rising steeply is suspect.
        for rel in ir.relations:
            src = ir.entity(rel["source_id"])
            tgt = ir.entity(rel["target_id"])
            if src is None or tgt is None:
                continue
            dy = (tgt["bounds"]["y"] + tgt["bounds"]["h"] / 2) - (src["bounds"]["y"] + src["bounds"]["h"] / 2)
            if dy < 0:
                issues.append(
                    WitnessIssue(
                        "orientation", rel["id"], 0.3,
                        f"relation {rel['kind']} points upward (source below target)",
                    )
                )

        # 4. Overflowing labels — text larger than its container.
        for e in ir.entities:
            if e["kind"] not in ("box", "label"):
                continue
            text = e.get("text") or ""
            b = e["bounds"]
            # crude text metric: ~0.62 * char count horizontal, 18px line height.
            est_w = 0.62 * len(text) * 16 if text else 0
            if est_w > b["w"] + EPS:
                issues.append(
                    WitnessIssue("overflow", e["id"], min(0.9, est_w / max(b["w"], EPS) * 0.5),
                                 f"label text ~{est_w:.0f}px exceeds box width {b['w']:.0f}px")
                )

        return issues

    def _repair(self, ir: IR, issues: list[WitnessIssue]) -> list[dict[str, Any]]:
        repairs: list[dict[str, Any]] = []

        # Remove orphan relations (delete dead arrows).
        orphan_ids = {i.entity_id for i in issues if i.kind == "orphan"}
        for rel_id in orphan_ids:
            ir.remove_relation(rel_id)
            repairs.append({"kind": "remove_relation", "entity_id": rel_id})

        # Separate overlapping same-ink boxes by pushing the later one sideways.
        seen: set[tuple[str, str]] = set()
        for issue in issues:
            if issue.kind != "overlap":
                continue
            pair = tuple(sorted([issue.entity_id, issue.pair_id or ""]))
            if pair in seen:
                continue
            seen.add(pair)
            a = ir.entity(issue.entity_id)
            b = ir.entity(issue.pair_id or "")
            if a is None or b is None:
                continue
            # push b to the right of a (simplest deterministic repair)
            push_x = a["bounds"]["x"] + a["bounds"]["w"] + self.padding
            if push_x > b["bounds"]["x"]:
                delta = push_x - b["bounds"]["x"]
                ir.update_entity(b["id"], bounds={
                    "x": push_x,
                    "y": b["bounds"]["y"],
                    "w": b["bounds"]["w"],
                    "h": b["bounds"]["h"],
                })
                repairs.append({"kind": "nudge", "entity_id": b["id"], "dx": delta, "dy": 0})

        # Grow boxes that overflow their label.
        for issue in issues:
            if issue.kind != "overflow":
                continue
            e = ir.entity(issue.entity_id)
            if e is None:
                continue
            text = e.get("text") or ""
            need_w = max(e["bounds"]["w"], 0.62 * len(text) * 16 + 2 * self.padding)
            if need_w > e["bounds"]["w"]:
                ir.update_entity(e["id"], bounds={
                    "x": e["bounds"]["x"],
                    "y": e["bounds"]["y"],
                    "w": need_w,
                    "h": max(e["bounds"]["h"], 40.0),
                })
                repairs.append({"kind": "resize", "entity_id": e["id"], "new_w": round(need_w, 1)})

        return repairs

    def _score(self, ir: IR, remaining: list[WitnessIssue]) -> float:
        """Continuous quality score in [0, 1] — 1.0 is a flawless plane."""
        n = max(len(ir.entities) + len(ir.relations), 1)
        penalty = sum(i.severity for i in remaining)
        return max(0.0, min(1.0, 1.0 - penalty / n))

    def _narrative(
        self, issues: list[WitnessIssue], repairs: list[dict[str, Any]], score: float
    ) -> str:
        """Human-voice report: what was seen, what was repaired, the score."""
        if not issues:
            return f"J'ai regardé ce que j'ai dessiné. Rien à réparer. Le score de qualité visuelle est de {score:.2f}."
        parts = [f"J'ai regardé ce que j'ai dessiné. J'ai vu {len(issues)} problème(s)"]
        kinds: dict[str, int] = {}
        for i in issues:
            kinds[i.kind] = kinds.get(i.kind, 0) + 1
        detail = ", ".join(f"{v} {k}" for k, v in sorted(kinds.items()))
        parts.append(detail)
        if repairs:
            parts.append(f"J'ai appliqué {len(repairs)} réparation(s)")
        parts.append(f"Le score de qualité visuelle est de {score:.2f}.")
        return " ".join(parts)
