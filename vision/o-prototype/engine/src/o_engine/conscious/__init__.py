"""Conscious — the living memory of O.

Conscious is the architecture that lets the O agent have a memory worthy of
the name: continuous online learning, three memory layers (superficial,
intermediate, deep), consolidating rest, concept compression, evocation recall,
a continuous field governed by the local Laplacian rule with Hebbian learning,
specialized cortices with cross-modal integration — and internal thought whose
output IS the field itself.
"""

from .cortex import Cortices
from .field import ConsciousField
from .graph import MemoryGraph
from .sleep import Consolidator

__all__ = ["ConsciousField", "Consolidator", "Cortices", "MemoryGraph"]
