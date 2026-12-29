"""The living graph — the first plateau of Conscious.

A directed graph of nodes and edges where every node is a fragment of knowledge
and every edge is an association between fragments. The graph is alive:

- **Ingestion** — incoming information becomes a node: a compact summary plus a
  semantic fingerprint (an embedding vector). The node also receives an
  *importance* and an *urgency* — the two seeds of its destiny in the field.
  It is compared to recent nodes; close fingerprints grow an edge.
- **Three layers** — superficial (the present: rich, detailed, fragile),
  intermediate (hours/days: the bridge), deep (stabilized knowledge: your
  cognitive identity). Nodes migrate downward through diffusion.
- **Importance & urgency** — two independent continuous dimensions: importance
  is intrinsic value (stable), urgency is temporal pressure (dynamic).
- **Natural forgetting** — time is an acid that dissolves weak connections.
  A forgotten node is not destroyed; it is just harder to reach, like a path
  reclaimed by vegetation.
- **Evocation** — recall is never keyword search: the question becomes a
  fingerprint, compared to all fingerprints in all layers, and the closest,
  most important, most urgent, most recent nodes surface. A reconstruction,
  never an extraction.

Example:

    >>> g = MemoryGraph()
    >>> _ = g.ingest("un inode stocke les métadonnées d'un fichier", importance=0.9)
    >>> _ = g.ingest("le laplacien diffuse chaque point vers la moyenne de ses voisins", importance=0.7)
    >>> _ = g.ingest("un inode contient la taille et les permissions", importance=0.8)
    >>> results = g.evoke("que contient un inode ?", top_k=2)
    >>> results[0].text  # the most relevant memory surfaces first
    'un inode contient la taille et les permissions'
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

# Layer depths: 0 = superficial (present), 1 = intermediate, 2 = deep (stable).
SUPERFICIAL, INTERMEDIATE, DEEP = 0, 1, 2
LAYER_NAMES = {SUPERFICIAL: "superficial", INTERMEDIATE: "intermediate", DEEP: "deep"}


def embed(text: str, dims: int = 64) -> list[float]:
    """Deterministic local semantic fingerprint (hashing bag-of-ngrams).

    Produces a unit-norm vector in ``dims`` dimensions from character n-grams
    (size 2 and 3). Two texts sharing n-grams land close in this space — enough
    for evocation without any network dependency. The LLM adapter can enrich
    fingerprints later; this is the always-available baseline.

    Args:
        text: Raw text to fingerprint.
        dims: Embedding dimensionality (power of two recommended).

    Returns:
        A unit-norm vector of ``dims`` floats.

    >>> len(embed("inode")) == 64
    True
    >>> import numpy as np
    >>> bool(abs(np.linalg.norm(embed("inode")) - 1.0) < 1e-9)
    True
    """
    vec = [0.0] * dims
    norm_text = text.lower().strip()
    for n in (2, 3):
        for i in range(len(norm_text) - n + 1):
            gram = norm_text[i : i + n]
            digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two fingerprint vectors.

    >>> float(cosine([1, 0, 0], [0, 1, 0]))
    0.0
    >>> float(cosine([1, 0, 0], [1, 0, 0]))
    1.0
    """
    dot = sum(x * y for x, y in zip(a, b))
    return dot  # vectors are unit-norm


@dataclass
class MemoryNode:
    """A fragment of knowledge in the living graph."""

    id: str
    text: str
    fingerprint: list[float]
    importance: float = 0.5  # intrinsic value, stable over time
    urgency: float = 0.0  # temporal pressure, dynamic
    layer: int = SUPERFICIAL
    strength: float = 1.0  # connection lifetime — decays without reinforcement
    created_at: float = field(default_factory=time.time)
    last_evoked_at: float = field(default_factory=time.time)
    source: str = "utterance"  # utterance | entity | projection | command

    def age_seconds(self, now: float | None = None) -> float:
        """Seconds since creation."""
        return (now or time.time()) - self.created_at

    def decay(self, rate: float = 0.05, now: float | None = None) -> None:
        """Natural forgetting: strength fades with age, importance slows it."""
        t = self.age_seconds(now) / 3600.0
        self.strength = max(0.05, self.strength - rate * t * (1.0 - self.importance))

    def reinforce(self, amount: float = 0.2) -> None:
        """Evocation or repetition strengthens the node back."""
        self.strength = min(1.0, self.strength + amount)
        self.last_evoked_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        """Serialize for persistence and reporting."""
        return {
            "id": self.id,
            "text": self.text,
            "importance": round(self.importance, 3),
            "urgency": round(self.urgency, 3),
            "layer": LAYER_NAMES[self.layer],
            "strength": round(self.strength, 3),
            "created_at": self.created_at,
            "last_evoked_at": self.last_evoked_at,
            "source": self.source,
        }


@dataclass
class MemoryEdge:
    """An association between two fragments."""

    source_id: str
    target_id: str
    weight: float = 0.5
    created_at: float = field(default_factory=time.time)


class MemoryGraph:
    """The three-layer living graph with evocation recall."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims
        self.nodes: dict[str, MemoryNode] = {}
        self.edges: list[MemoryEdge] = []

    # ------------------------------------------------------------ ingestion
    def ingest(
        self,
        text: str,
        importance: float = 0.5,
        urgency: float = 0.0,
        source: str = "utterance",
        fingerprint_text: str | None = None,
    ) -> MemoryNode:
        """Transform incoming information into a node and link it to its neighbors.

        The new node is placed in the superficial layer, compared to recent
        nodes, and an edge is grown toward every node whose fingerprint is close.

        Args:
            text: The information (compact summary of a sentence/file/observation).
            importance: Intrinsic value 0..1 (architectural decisions high, trivial low).
            urgency: Temporal pressure 0..1 (deadline-driven, dynamic).
            source: Origin tag: utterance, entity, projection, command.
            fingerprint_text: Optional text used for the semantic fingerprint
                instead of ``text``. This is the semantic-enrichment hook
                (Phase 21): an LLM-canonicalized form ("inode, métadonnées,
                fichier") produces a fingerprint that captures meaning, not
                just lexical n-grams. The stored node keeps ``text`` for
                display; only the fingerprint changes.

        Returns:
            The created node.

        >>> g = MemoryGraph(); n = g.ingest("les inodes sont les fiches d'identité des fichiers", importance=0.9)
        >>> n.layer == SUPERFICIAL and n.importance == 0.9
        True
        >>> n2 = g.ingest("l'inode", importance=0.8, fingerprint_text="inode métadonnées fichier")
        >>> bool(abs(n2.fingerprint[0] - embed("inode métadonnées fichier")[0]) < 1e-9)
        True
        """
        node = MemoryNode(
            id=f"mem_{uuid.uuid4().hex[:12]}",
            text=text.strip(),
            fingerprint=embed(fingerprint_text or text, self.dims),
            importance=max(0.0, min(1.0, importance)),
            urgency=max(0.0, min(1.0, urgency)),
            source=source,
        )
        # Link to close recent neighbors (association by semantic proximity).
        for other in self.nodes.values():
            if other.age_seconds() > 3600 * 24:
                continue  # only recent nodes seed edges
            sim = cosine(node.fingerprint, other.fingerprint)
            if sim > 0.25:
                self.edges.append(MemoryEdge(node.id, other.id, weight=sim))
        self.nodes[node.id] = node
        return node

    # --------------------------------------------------------------- evocation
    def evoke(self, query: str, top_k: int = 3) -> list[MemoryNode]:
        """Recall by evocation: fingerprint proximity + importance + urgency + recency.

        The question becomes a fingerprint, compared to all fingerprints in all
        layers; the closest nodes are surfaced, favored by importance, urgency
        and recency. Evocation reinforces the surfaced nodes.

        Args:
            query: The question or stimulus text.
            top_k: Maximum number of memories to surface.

        Returns:
            The most relevant nodes, best first.

        >>> g = MemoryGraph()
        >>> _ = g.ingest("un inode stocke les métadonnées d'un fichier", importance=0.9)
        >>> hits = g.evoke("métadonnées fichier")
        >>> hits and hits[0].text.startswith("un inode")
        True
        """
        if not self.nodes:
            return []
        q = embed(query, self.dims)
        now = time.time()
        scored: list[tuple[float, MemoryNode]] = []
        for node in self.nodes.values():
            sim = cosine(q, node.fingerprint)
            recency = math.exp(-node.age_seconds(now) / (3600.0 * 24.0))
            score = (
                2.0 * sim
                + 1.0 * node.importance
                + 0.5 * node.urgency
                + 0.3 * recency
                + 0.2 * node.strength
            )
            scored.append((score, node))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [n for _, n in scored[:top_k]]
        for n in hits:
            n.reinforce()
        return hits

    # ------------------------------------------------------------ consolidation
    def age_all(self, rate: float = 0.05) -> None:
        """Let time dissolve weak connections (natural forgetting pass)."""
        for node in self.nodes.values():
            node.decay(rate)

    def diffuse(self, depth: int = 1) -> list[MemoryNode]:
        """Diffusion: surface nodes sink toward deeper layers when well connected.

        A superficial node that found connections with intermediate nodes moves
        down; after enough reinforcement, it reaches the deep layer. What is
        important survives; what is trivial keeps fading.

        Args:
            depth: How many layer steps to descend at most in this pass.

        Returns:
            The nodes that changed layer.
        """
        moved: list[MemoryNode] = []
        for node in self.nodes.values():
            if node.layer >= DEEP:
                continue
            neighbors = self._neighbors(node.id)
            support = (
                sum(e.weight for e in neighbors) / max(len(neighbors), 1)
                if neighbors
                else 0.0
            )
            # A node descends when it is important and has at least one
            # supporting association (the bridge toward deeper layers).
            if node.importance > 0.55 and support >= 0.25:
                node.layer = min(DEEP, node.layer + depth)
                moved.append(node)
        return moved

    def compress(self, threshold: float = 0.86) -> list[MemoryNode]:
        """Compression: close deep nodes fuse into one concept.

        When several deep-layer nodes are semantically very close, they merge
        into a single node holding the common essence, connected to all the
        neighbors the originals had. This is concept formation — the abstract
        "chat" built from a hundred seen cats.

        Args:
            threshold: Cosine similarity above which two deep nodes fuse.

        Returns:
            The newly formed concept nodes.

        >>> g = MemoryGraph()
        >>> for t in ["le chat a quatre pattes", "le chat miaule", "le chat dort beaucoup"]:
        ...     _ = g.ingest(t, importance=0.9)
        >>> _ = g.diffuse(depth=2)  # bring them to the deep layer
        >>> concepts = g.compress(threshold=0.2)  # permissive threshold for the test
        >>> len(concepts) >= 1
        True
        """
        deep = [n for n in self.nodes.values() if n.layer == DEEP]
        formed: list[MemoryNode] = []
        merged: set[str] = set()
        for i, a in enumerate(deep):
            if a.id in merged:
                continue
            cluster = [a]
            for b in deep[i + 1 :]:
                if b.id in merged:
                    continue
                if cosine(a.fingerprint, b.fingerprint) >= threshold:
                    cluster.append(b)
            if len(cluster) < 2:
                continue
            concept_text = " · ".join(sorted({n.text for n in cluster}))
            concept = MemoryNode(
                id=f"con_{uuid.uuid4().hex[:12]}",
                text=f"[concept] {concept_text[:120]}",
                fingerprint=embed(concept_text, self.dims),
                importance=max(n.importance for n in cluster),
                urgency=max(n.urgency for n in cluster),
                layer=DEEP,
                strength=1.0,
                source="compression",
            )
            for n in cluster:
                merged.add(n.id)
            self.nodes[concept.id] = concept
            # Reconnect the concept to everything the originals knew.
            for n in cluster:
                for e in self._neighbors(n.id):
                    other_id = e.target_id if e.source_id == n.id else e.source_id
                    if other_id not in {m.id for m in cluster} and other_id in self.nodes:
                        self.edges.append(MemoryEdge(concept.id, other_id, weight=e.weight))
            formed.append(concept)
        for mid in merged:
            self.nodes.pop(mid, None)
        return formed

    # --------------------------------------------------------------- internals
    def _neighbors(self, node_id: str) -> list[MemoryEdge]:
        return [e for e in self.edges if e.source_id == node_id or e.target_id == node_id]

    def stats(self) -> dict[str, Any]:
        """Summary statistics for reports and the living background."""
        layers = {SUPERFICIAL: 0, INTERMEDIATE: 0, DEEP: 0}
        for n in self.nodes.values():
            layers[n.layer] = layers.get(n.layer, 0) + 1
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "layers": {LAYER_NAMES[k]: v for k, v in layers.items()},
            "mean_strength": round(
                sum(n.strength for n in self.nodes.values()) / max(len(self.nodes), 1), 3
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        """Full persistent snapshot of the graph."""
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.__dict__ for e in self.edges],
        }

    def restore(self, data: dict[str, Any]) -> None:
        """Reload a previously persisted snapshot."""
        self.nodes = {}
        self.edges = []
        for nd in data.get("nodes", []):
            node = MemoryNode(
                id=nd["id"],
                text=nd["text"],
                fingerprint=embed(nd["text"], self.dims),
                importance=nd.get("importance", 0.5),
                urgency=nd.get("urgency", 0.0),
                layer={"superficial": 0, "intermediate": 1, "deep": 2}.get(nd.get("layer"), 0),
                strength=nd.get("strength", 1.0),
                created_at=nd.get("created_at", time.time()),
                last_evoked_at=nd.get("last_evoked_at", time.time()),
                source=nd.get("source", "utterance"),
            )
            self.nodes[node.id] = node
        for ed in data.get("edges", []):
            self.edges.append(MemoryEdge(ed["source_id"], ed["target_id"], ed.get("weight", 0.5)))
