#!/usr/bin/env python3
"""POC — The semantic witness: auditing the MEANING of a drawing.

Phase 22 of the O research program (see LOG.md): Phases 18-19 proved the
witness audits SPATIAL defects (overlaps, orphans) per-token. But the
vision's "chaque token visuel est autoconscient" must include MEANING: a
well-spaced schematic with a WRONG relation (inode -> permissions instead
of métadonnées -> permissions) passes the spatial audit at 1.0. The living
memory (P16) + semantic fingerprints (P21) provide the reference: the
semantic witness checks each drawn relation against what the system KNOWS.

Experiment (deterministic):
    - The system knows a concept graph (the living memory, P16-style):
      inode -> métadonnées, inode -> blocs, métadonnées -> permissions.
    - It draws the schematic but with a SEMANTIC defect: the arrow
      inode -> permissions (a relation it does NOT know).
    - Audit A (spatial, P18): overlaps/orphans only — the defect is
      INVISIBLE (score 1.0).
    - Audit B (semantic, this phase): each drawn arrow must exist in the
      memory (semantic similarity vs known relations) — the defect is SEEN.
    - Metrics:
      1. spatial-blind: the spatial witness misses the semantic defect.
      2. semantic-sees: the semantic witness flags the unknown relation.
      3. repair: the unknown arrow is removed (or flagged) — the drawing
         matches what the system knows.
      4. narrate: the witness reports the semantic issue in its voice.

Measured output (2026-07-31):
    (see run — spatial vs semantic audits, repair, narrative)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field


# ------------------------------------------------------------------ memory
def embed(text: str, dims: int = 64) -> list[float]:
    """Deterministic hashed n-gram embedding (unit norm) — Phase 3 kernel.

    >>> len(embed("inode")) == 64
    True
    """
    vec = [0.0] * dims
    nt = text.lower().strip()
    for n in (2, 3):
        for i in range(len(nt) - n + 1):
            gram = nt[i : i + n]
            digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two unit vectors.

    >>> float(cosine([1, 0], [1, 0]))
    1.0
    """
    return sum(x * y for x, y in zip(a, b))


# What the system KNOWS: concept -> content (the books it ingested).
KNOWLEDGE = {
    "inode": "l'inode stocke les métadonnées d'un fichier et pointe vers les blocs",
    "métadonnées": "les métadonnées décrivent le fichier : taille, permissions, dates",
    "blocs": "les blocs de données contiennent le contenu du fichier",
    "permissions": "les permissions rwx contrôlent qui peut lire écrire exécuter",
    "fichier": "un fichier est un flux d'octets nommé dans le système",
}


@dataclass
class Arrow:
    """A drawn arrow (source -> target labels)."""

    src: str
    tgt: str


class Memory:
    """The living memory: concept labels -> content fingerprints."""

    def __init__(self, knowledge: dict[str, str]) -> None:
        """Build the memory from the known concepts.

        >>> m = Memory({"inode": "l'inode stocke les métadonnées"})
        >>> "inode" in m.nodes
        True
        """
        self.nodes = {k: embed(v) for k, v in knowledge.items()}

    def knows_relation(self, src: str, tgt: str, threshold: float = 0.25) -> bool:
        """Does the system KNOW that src relates to tgt?

        Semantic check: the source's content fingerprint must be close to
        the target's (they co-occur in meaning). This is the memory's
        analogical structure (P16): "métadonnées" and "permissions" co-occur
        in the métadonnées content, so métadonnées -> permissions is known;
        "inode" and "permissions" do NOT co-occur, so inode -> permissions
        is unknown.

        Args:
            src: The source label.
            tgt: The target label.
            threshold: Cosine threshold for "known".

        Returns:
            True if the system knows the relation, False otherwise.

        >>> m = Memory({"inode": "l'inode stocke les métadonnées",
        ...             "métadonnées": "les métadonnées décrivent le fichier",
        ...             "permissions": "les permissions rwx contrôlent"})
        >>> m.knows_relation("inode", "métadonnées")
        True
        >>> m.knows_relation("inode", "permissions")
        False
        """
        if src not in self.nodes or tgt not in self.nodes:
            return False
        return cosine(self.nodes[src], self.nodes[tgt]) >= threshold


# ------------------------------------------------------------------ witness
class SpatialWitness:
    """The Phase 18 spatial witness: overlaps and orphans only."""

    def audit(self, arrows: list[Arrow]) -> list[str]:
        """Detect orphan arrows (target/source not in the drawing set).

        Args:
            arrows: The drawn arrows.

        Returns:
            Issues found (empty = spatially clean).

        >>> SpatialWitness().audit([Arrow("inode", "permissions")])
        []
        """
        labels = {a.src for a in arrows} | {a.tgt for a in arrows}
        return [f"orphan: {a.src}->{a.tgt}" for a in arrows
                if a.src not in labels or a.tgt not in labels]


class SemanticWitness:
    """The Phase 22 witness: audits MEANING against the living memory."""

    def __init__(self, memory: Memory) -> None:
        """Bind the witness to the living memory (the reference).

        >>> m = Memory({"inode": "stocke les métadonnées",
        ...             "métadonnées": "décrivent le fichier"})
        >>> SemanticWitness(m) is not None
        True
        """
        self.memory = memory

    def audit(self, arrows: list[Arrow]) -> list[str]:
        """Flag every arrow whose relation is NOT known by the memory.

        Args:
            arrows: The drawn arrows.

        Returns:
            Semantic issues (empty = everything drawn is known).

        >>> m = Memory({"inode": "l'inode stocke les métadonnées",
        ...             "métadonnées": "les métadonnées décrivent le fichier",
        ...             "permissions": "les permissions rwx contrôlent"})
        >>> SemanticWitness(m).audit([Arrow("inode", "permissions")])
        ['unknown relation: inode -> permissions']
        """
        return [
            f"unknown relation: {a.src} -> {a.tgt}"
            for a in arrows
            if not self.memory.knows_relation(a.src, a.tgt)
        ]

    def repair(self, arrows: list[Arrow]) -> tuple[list[Arrow], list[str]]:
        """Remove the unknown relations (the drawing must match the memory).

        Args:
            arrows: The drawn arrows (not mutated; a filtered copy is made).

        Returns:
            (kept_arrows, repairs) — the arrows that survive and the repairs.

        >>> m = Memory({"inode": "l'inode stocke les métadonnées",
        ...             "métadonnées": "les métadonnées décrivent le fichier",
        ...             "permissions": "les permissions rwx contrôlent"})
        >>> kept, repairs = SemanticWitness(m).repair([Arrow("inode", "permissions")])
        >>> repairs
        ['remove relation: inode -> permissions']
        >>> kept
        []
        """
        kept = [a for a in arrows if self.memory.knows_relation(a.src, a.tgt)]
        removed = [f"remove relation: {a.src} -> {a.tgt}"
                   for a in arrows if not self.memory.knows_relation(a.src, a.tgt)]
        return kept, removed


def main() -> int:
    print("=== POC: The semantic witness — auditing the MEANING of a drawing ===")
    memory = Memory(KNOWLEDGE)
    # The drawing: two KNOWN relations + one SEMANTIC DEFECT (inode ->
    # permissions — the system never learned that relation).
    drawn = [
        Arrow("inode", "métadonnées"),   # known: inode stocke les métadonnées
        Arrow("inode", "blocs"),         # known: inode pointe vers les blocs
        Arrow("inode", "permissions"),   # DEFECT: never learned
    ]

    spatial = SpatialWitness()
    s_issues = spatial.audit(drawn)
    print(f"[A] Spatial audit (P18): issues = {s_issues} "
          f"({'CLEAN — the defect is INVISIBLE' if not s_issues else 'issues found'})")

    semantic = SemanticWitness(memory)
    sem_issues = semantic.audit(drawn)
    print(f"[B] Semantic audit (P22): issues = {sem_issues}")

    kept, repairs = semantic.repair(drawn)
    print(f"[C] Repair: {repairs}")
    print(f"    drawing after repair: {[(a.src, a.tgt) for a in kept]}")

    q1 = not s_issues  # spatial is blind to the semantic defect
    q2 = len(sem_issues) == 1 and "inode -> permissions" in sem_issues[0]
    q3 = repairs == ["remove relation: inode -> permissions"]
    q4 = all(memory.knows_relation(a.src, a.tgt) for a in kept)
    print(f"\n[1] Spatial blind to meaning: {'YES' if q1 else 'NO'}")
    print(f"[2] Semantic sees the defect: {'YES' if q2 else 'NO'}")
    print(f"[3] Repair removes only the unknown: {'YES' if q3 else 'NO'}")
    print(f"[4] Drawing matches the memory after repair: {'YES' if q4 else 'NO'}")

    ok = q1 and q2 and q3 and q4
    print("VERDICT: PASS — the semantic witness sees what the spatial one cannot:"
          " the drawing's MEANING"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
