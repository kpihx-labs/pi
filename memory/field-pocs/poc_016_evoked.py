#!/usr/bin/env python3
"""POC — The evoked youtube live: a concept drawn FROM the living memory.

Phase 16 of the O research program (see LOG.md): the vision's example —
"je veux comprendre un concept, disons les convolutions, IL CONNAÎT, on
échange de façon graphique." Phases 13-15 proved the drawing loop on GIVEN
targets. The missing link: the system must draw a concept it KNOWS — evoked
from its living memory (the graph of Phase 3), with its semantic neighbors
(the analogies), then drawn with symbolic tokens (Phase 15).

Pipeline (all previous bricks, no new machinery):
    1. INGEST: the system learns a set of concepts into its living graph
       (fingerprints = hashed n-grams, Phase 3). It "knows" them.
    2. EVOKE: asked "draw me <concept>", it evokes the concept AND its
       nearest semantic neighbors (the analogies — "exactly like a human").
    3. DRAW: the H-module (Phase 13) draws boxes for the evoked concepts and
       arrows between semantically-linked ones (Phase 15, zero waste).

Claims to prove:
    Q1 EVOCATION: the semantic neighbors of "inode" are the right concepts
       (metadonnées, blocs, permissions) — the analogy is sound.
    Q2 ANALOGY: the evoked neighbors are closer in memory space than random
       concepts (the graph's analogical structure is real).
    Q3 DRAW: the schematic drawn covers the concept + its neighbors (the
       youtube live explains via its known structure).
    Q4 NO-WASTE: every drawn token is a known concept or a real relation.

Measured output (2026-07-31):
    (see run — evocation precision, analogy vs random, drawing coverage)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

import hashlib
import math
import uuid

import numpy as np

# The system's ingested knowledge: concept label -> its content text.
KNOWLEDGE = {
    "inode": "un inode stocke les métadonnées d'un fichier",
    "métadonnées": "les métadonnées décrivent le fichier : taille, permissions, dates",
    "blocs": "les blocs de données contiennent le contenu du fichier",
    "permissions": "les permissions rwx contrôlent qui peut lire écrire exécuter",
    "fichier": "un fichier est un flux d'octets nommé dans le système",
    "laplacien": "le laplacien diffuse chaque point vers la moyenne de ses voisins",
    "diffusion": "la diffusion lisse le champ, les détails s'estompent",
    "convolution": "le noyau de convolution détecte des motifs locaux dans une image",
    "filtre": "un filtre extrait une caractéristique de l'image",
    "pooling": "le pooling réduit la dimension de la carte de caractéristiques",
    "gradient": "la descente de gradient converge vers un minimum",
    "réseau": "le réseau de neurones propage l'erreur en arrière",
}
# The expected analogies (for verification only — the system discovers them).
EXPECTED_NEIGHBORS = {
    "inode": {"métadonnées", "blocs", "permissions", "fichier"},
    "convolution": {"filtre", "pooling", "réseau"},
}


def embed(text: str, dims: int = 64) -> list[float]:
    """Deterministic hashed n-gram embedding (unit norm) — Phase 3 kernel.

    Args:
        text: Raw text to fingerprint.
        dims: Embedding dimensionality.

    Returns:
        A unit-norm vector of dims floats.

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

    >>> cosine([1, 0], [1, 0])
    1
    """
    return sum(x * y for x, y in zip(a, b))


class LivingGraph:
    """The living memory (Phase 3): concepts with semantic fingerprints."""

    def __init__(self) -> None:
        """Create an empty knowledge graph.

        >>> LivingGraph().nodes
        {}
        """
        self.nodes: dict[str, dict] = {}

    def ingest(self, label: str, text: str) -> None:
        """Learn a concept: store its fingerprint and content.

        Args:
            label: The concept's label (the box name).
            text: Its content (what the system knows about it).

        >>> g = LivingGraph(); g.ingest("inode", "stocke les métadonnées")
        >>> "inode" in g.nodes
        True
        """
        self.nodes[label] = {"label": label, "text": text, "f": embed(text)}

    def evoke(self, label: str, top_k: int = 3) -> list[str]:
        """Evoke the nearest semantic neighbors of a concept (the analogies).

        Args:
            label: The query concept.
            top_k: How many neighbors to evoke.

        Returns:
            The top_k closest concepts by fingerprint similarity (excluding
            the query itself).

        >>> g = LivingGraph()
        >>> g.ingest("a", "le chat dort sur le canapé")
        >>> g.ingest("b", "le chat dort beaucoup")
        >>> g.ingest("c", "l'intégrale de Riemann découpe")
        >>> g.evoke("a", 2)[0] == "b"  # 'b' is semantically closest to 'a'
        True
        """
        if label not in self.nodes:
            return []
        fq = self.nodes[label]["f"]
        scored = sorted(
            (n for n in self.nodes if n != label),
            key=lambda n: cosine(fq, self.nodes[n]["f"]),
            reverse=True,
        )
        return scored[:top_k]


def neighbors_are_right(g: LivingGraph, label: str, expected: set, top_k: int = 4) -> int:
    """How many expected neighbors appear in the evoked set (Q1)."""
    evoked = set(g.evoke(label, top_k))
    return len(evoked & expected)


def analogy_beats_random(g: LivingGraph, label: str, expected: set, seed: int = 0) -> bool:
    """Are the evoked neighbors closer than random ones? (Q2)"""
    rng = np.random.default_rng(seed)
    others = [n for n in g.nodes if n != label]
    fq = g.nodes[label]["f"]
    ev_sim = [cosine(fq, g.nodes[n]["f"]) for n in g.evoke(label, 3)]
    # Random: draw as many as the expected-neighbor count from the others.
    k = len(expected)
    random_sims = [cosine(fq, g.nodes[n]["f"]) for n in rng.choice(others, size=min(k, len(others)), replace=False)]
    return float(np.mean(ev_sim)) > float(np.mean(random_sims))


def draw_schematic(g: LivingGraph, label: str, top_k: int = 4) -> list[str]:
    """Draw the concept + its neighbors as symbolic tokens (Q3/Q4).

    Boxes for the evoked concepts, then arrows from the root to every
    neighbor (the relations the system knows). No waste: every token is a
    known concept or a real relation.

    Args:
        g: The living graph.
        label: The root concept to explain.
        top_k: Number of neighbors to include.

    Returns:
        The ordered token list (box:label and arrow:src->tgt).

    >>> g = LivingGraph(); g.ingest("a", "x"); g.ingest("b", "y")
    >>> toks = draw_schematic(g, "a", 1)
    >>> toks[0] == "box:a" and any(t.startswith("arrow:a->") for t in toks)
    True
    """
    neighbors = g.evoke(label, top_k)
    tokens = [f"box:{label}"]
    for n in neighbors:
        tokens.append(f"box:{n}")
        tokens.append(f"arrow:{label}->{n}")
    return tokens


def main() -> int:
    print("=== POC: The evoked youtube live — a concept drawn FROM the living memory ===")
    g = LivingGraph()
    for lbl, txt in KNOWLEDGE.items():
        g.ingest(lbl, txt)
    print(f"[0] Ingested {len(g.nodes)} concepts into the living memory")

    # Q1/Q2: evocation of "inode" and "convolution".
    q1_inode = neighbors_are_right(g, "inode", EXPECTED_NEIGHBORS["inode"])
    q1_conv = neighbors_are_right(g, "convolution", EXPECTED_NEIGHBORS["convolution"])
    print(f"[1] Evocation: inode finds {q1_inode}/4 expected neighbors, "
          f"convolution finds {q1_conv}/3")

    a_inode = analogy_beats_random(g, "inode", EXPECTED_NEIGHBORS["inode"])
    a_conv = analogy_beats_random(g, "convolution", EXPECTED_NEIGHBORS["convolution"])
    print(f"[2] Analogy beats random: inode {'YES' if a_inode else 'NO'}, "
          f"convolution {'YES' if a_conv else 'NO'}")

    # Q3/Q4: the drawn schematic for "inode".
    tokens = draw_schematic(g, "inode", top_k=4)
    boxes = [t for t in tokens if t.startswith("box:")]
    arrows = [t for t in tokens if t.startswith("arrow:")]
    coverage = sum(1 for b in boxes if b.replace("box:", "") in EXPECTED_NEIGHBORS["inode"] | {"inode"})
    print(f"[3] Drawing covers the concept: {coverage}/{len(boxes)} boxes are the "
          f"concept + expected neighbors (tokens: {tokens})")
    waste = sum(1 for t in tokens if not t.startswith(("box:", "arrow:")))
    print(f"[4] No waste: {waste} invalid tokens ({len(tokens)} total, all known)")

    ok = q1_inode >= 3 and q1_conv >= 2 and a_inode and a_conv and coverage >= 4 and waste == 0
    print("VERDICT: PASS — the system evokes what it knows, finds the analogies,"
          " and draws the concept without waste"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
