"""The rest that consolidates — the sleep of Conscious.

Continuous learning needs rest. Awake, the system ingests fast, creates shallow
links, reacts to stimuli. During rest — when the system detects a lull, no new
ingestion — it consolidates:

1. **Aging** — all nodes age; time is an acid dissolving weak connections.
2. **Diffusion** — superficial nodes sink toward intermediate and deep layers
   when they found support, carrying the important upward, letting the trivial
   fade.
3. **Compression** — in the deepest layer, semantically close nodes fuse into
   concepts (the "night" timescale: details lost, essence kept).

Rest is not a pause in learning. It is part of learning. The three timescales
of consciousness — present (ingestion), interval (this consolidator), night
(deep compression) — run in an endless cycle.

Example:

    >>> c = Consolidator(); g = MemoryGraph()
    >>> c.consolidate(g)  # no-op on an empty memory
    {'aged': 0, 'diffused': 0, 'compressed': 0}
"""

from __future__ import annotations

from typing import Any

from .graph import MemoryGraph


class Consolidator:
    """Runs the rest cycle over a MemoryGraph: aging -> diffusion -> compression."""

    def __init__(
        self,
        aging_rate: float = 0.05,
        diffusion_depth: int = 1,
        compress_threshold: float = 0.86,
    ) -> None:
        self.aging_rate = aging_rate
        self.diffusion_depth = diffusion_depth
        self.compress_threshold = compress_threshold

    def consolidate(self, graph: MemoryGraph) -> dict[str, Any]:
        """Execute one full rest cycle on the given graph.

        Args:
            graph: The living graph to consolidate.

        Returns:
            A report with counts of aged nodes, diffused nodes and compressed
            concepts.

        >>> g = MemoryGraph(); _ = g.ingest("a", importance=0.9)
        >>> r = Consolidator().consolidate(g)
        >>> set(r) == {"aged", "diffused", "compressed"}
        True
        """
        graph.age_all(self.aging_rate)
        diffused = graph.diffuse(self.diffusion_depth)
        compressed = graph.compress(self.compress_threshold)
        return {
            "aged": len(graph.nodes),
            "diffused": len(diffused),
            "compressed": len(compressed),
        }
