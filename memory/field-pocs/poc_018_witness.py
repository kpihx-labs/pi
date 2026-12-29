#!/usr/bin/env python3
"""POC — The self-aware witness: the system looks at its OWN drawing.

Phase 18 of the O research program (see LOG.md): O.md's core claim —
"L'agent se regarde dessiner... si le problème persiste, il le signale." And
the vision: "il est autoconscient de ce qu'il fait — pas qu'il pond une
image puis la regarde avant d'ajuster, non, chaque token visuel est
autoconscient." The engine already implements a Witness (audit + repair +
quality score); this phase proves the SAME loop on the symbolic schematic
drawn from memory (Phase 16), closing the loop: EVOKE -> DRAW -> LOOK ->
REPAIR -> NARRATE.

Pipeline (all previous bricks + the witness):
    1. EVOKE (P16): the system draws its known concept graph symbolically.
    2. DRAW with a DEFECT introduced: one box placed overlapping another
       (the drawing is not yet perfect — the witness must catch it).
    3. LOOK (the witness): audit the schematic — overlaps, orphan arrows,
       labels overflowing their boxes.
    4. REPAIR: separate the overlapping boxes, delete orphan arrows.
    5. NARRATE: the witness reports what it saw and did (O.md: "J'ai regardé
       ce que j'ai dessiné... Le score de qualité visuelle est de...").
    6. RE-AUDIT: after repair, the score must be 1.0 (the system looks again
       before delivering — O.md: "L'humain ne reçoit jamais un schéma que
       l'agent n'a pas regardé").

Claims to prove:
    Q1 SEES: the witness detects the defect (score < 1.0, issues reported).
    Q2 REPAIRS: the overlap is separated, the orphan arrow is deleted.
    Q3 RE-LOOKS: after repair the score is 1.0 (no residual issues).
    Q4 NARRATES: the report is in the agent's voice (O.md narrative).

Measured output (2026-07-31):
    (see run — audit issues, repairs, quality score before/after, narrative)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Box:
    """A symbolic box on the schematic with a position and a label."""

    label: str
    x: float
    y: float
    w: float = 100.0
    h: float = 50.0


@dataclass
class Arrow:
    """A symbolic arrow between two boxes."""

    src: str
    tgt: str


@dataclass
class Schematic:
    """The drawn schematic: boxes and arrows (the symbolic IR)."""

    boxes: list[Box] = field(default_factory=list)
    arrows: list[Arrow] = field(default_factory=list)

    def box(self, label: str) -> Box | None:
        """Find a box by label.

        >>> Schematic([Box("a", 0, 0)]).box("a").label
        'a'
        """
        return next((b for b in self.boxes if b.label == label), None)


def _overlap(a: Box, b: Box) -> float:
    """Normalized overlap area between two boxes (0 = none, 1 = total).

    >>> _overlap(Box("a", 0, 0, 10, 10), Box("b", 5, 5, 10, 10))
    0.25
    """
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    if inter <= 1e-6:
        return 0.0
    return inter / min(a.w * a.h, b.w * b.h)


class Witness:
    """The visual consciousness: audit, repair, score, narrate (O.md).

    The witness looks at the schematic, finds defects (overlaps, orphan
    arrows), repairs them, looks again, and reports in the agent's voice.
    """

    def __init__(self, max_overlap: float = 0.1) -> None:
        self.max_overlap = max_overlap

    def audit(self, s: Schematic) -> list[str]:
        """Detect defects: same-area overlaps and orphan arrows.

        Args:
            s: The schematic to inspect.

        Returns:
            A list of defect descriptions (empty = clean).

        >>> s = Schematic([Box("a", 0, 0), Box("b", 10, 10)])
        >>> Witness().audit(s)
        ['overlap: a <-> b']
        """
        issues: list[str] = []
        labels = {b.label for b in s.boxes}
        for i, a in enumerate(s.boxes):
            for b in s.boxes[i + 1 :]:
                if _overlap(a, b) > self.max_overlap:
                    issues.append(f"overlap: {a.label} <-> {b.label}")
        for ar in s.arrows:
            if ar.src not in labels or ar.tgt not in labels:
                issues.append(f"orphan arrow: {ar.src}->{ar.tgt}")
        return issues

    def repair(self, s: Schematic) -> list[str]:
        """Fix defects: separate overlaps, delete orphan arrows.

        Args:
            s: The schematic (mutated in place).

        Returns:
            The list of repairs applied.

        >>> s = Schematic([Box("a", 0, 0), Box("b", 10, 10)],
        ...               [Arrow("a", "ghost")])
        >>> Witness().repair(s)
        ['nudge: b', 'remove-arrow: a->ghost']
        """
        repairs: list[str] = []
        for i, a in enumerate(s.boxes):
            for b in s.boxes[i + 1 :]:
                if _overlap(a, b) > self.max_overlap:
                    b.x = a.x + a.w + 12.0  # push right of a
                    repairs.append(f"nudge: {b.label}")
        labels = {b.label for b in s.boxes}
        # Capture the orphans BEFORE filtering (they are the ones removed).
        removed = [
            f"remove-arrow: {ar.src}->{ar.tgt}"
            for ar in s.arrows
            if ar.src not in labels or ar.tgt not in labels
        ]
        s.arrows = [ar for ar in s.arrows if ar.src in labels and ar.tgt in labels]
        return repairs + removed

    def score(self, s: Schematic) -> float:
        """Visual quality in [0, 1]: 1.0 = a flawless schematic.

        >>> Witness().score(Schematic([Box("a", 0, 0), Box("b", 200, 0)]))
        1.0
        """
        n = max(len(s.boxes) + len(s.arrows), 1)
        issues = self.audit(s)
        return max(0.0, 1.0 - len(issues) / n)

    def narrate(self, before: list[str], repairs: list[str], score: float) -> str:
        """The agent's report in O.md's voice.

        Args:
            before: Issues detected on first look.
            repairs: Repairs applied.
            score: Quality score after repair.

        Returns:
            The spoken narrative.

        >>> Witness().narrate(["overlap"], ["nudge"], 1.0).startswith("J'ai")
        True
        """
        if not before:
            return (f"J'ai regardé ce que j'ai dessiné. Rien à réparer. "
                    f"Le score de qualité visuelle est de {score:.2f}.")
        parts = [f"J'ai regardé ce que j'ai dessiné. J'ai vu {len(before)} problème(s)"]
        if repairs:
            parts.append(f"J'ai appliqué {len(repairs)} réparation(s)")
        parts.append(f"Le score de qualité visuelle est de {score:.2f}.")
        return " ".join(parts)


def main() -> int:
    print("=== POC: The self-aware witness — the system looks at its OWN drawing ===")
    # The schematic drawn from memory (P16), with a DEFECT introduced:
    # box "blocs" overlaps "métadonnées", and there is an orphan arrow
    # (inode -> a box that was never drawn).
    s = Schematic(
        boxes=[
            Box("inode", 0, 0),
            Box("métadonnées", 100, 0),
            Box("blocs", 120, 10),  # OVERLAPS métadonnées (introduced defect)
            Box("permissions", 300, 0),
        ],
        arrows=[
            Arrow("inode", "métadonnées"),
            Arrow("inode", "blocs"),
            Arrow("métadonnées", "permissions"),
            Arrow("inode", "ghost"),  # ORPHAN (introduced defect)
        ],
    )
    w = Witness()

    score0 = w.score(s)
    issues0 = w.audit(s)
    print(f"[A] First look: quality score {score0:.2f}, issues: {issues0}")

    repairs = w.repair(s)
    print(f"[B] Repairs applied: {repairs}")

    score1 = w.score(s)
    issues1 = w.audit(s)
    print(f"[C] Second look (before delivering): score {score1:.2f}, "
          f"residual issues: {issues1}")

    narrative = w.narrate(issues0, repairs, score1)
    print(f"[D] The agent reports: \"{narrative}\"")

    q1 = score0 < 1.0 and len(issues0) >= 2  # sees the defects
    q2 = any(r.startswith("nudge") for r in repairs) and any(r.startswith("remove-arrow") for r in repairs)
    q3 = score1 == 1.0 and not issues1  # re-looks clean
    q4 = narrative.startswith("J'ai regardé")  # narrates in its voice
    print(f"\n[1] SEES the defects (score {score0:.2f} < 1, {len(issues0)} issues): "
          f"{'YES' if q1 else 'NO'}")
    print(f"[2] REPAIRS them (nudge + remove-arrow): {'YES' if q2 else 'NO'}")
    print(f"[3] RE-LOOKS clean before delivering (score {score1:.2f}): "
          f"{'YES' if q3 else 'NO'}")
    print(f"[4] NARRATES in its voice: {'YES' if q4 else 'NO'}")

    ok = q1 and q2 and q3 and q4
    print("VERDICT: PASS — the system looks at its own drawing, repairs it,"
          " and only then delivers, narrating what it saw"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
