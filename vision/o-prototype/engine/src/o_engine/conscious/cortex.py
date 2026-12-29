"""Cortices — specialized fields and cross-modal integration.

A single uniform field can learn, but its capacity is limited. The human brain
uses several specialized fields — cortices — connected by bundles of fibers.
Each cortex is a field with its own dimensions, its own internal connections,
its own learning dynamics. What makes the system more than a collection of
isolated fields is the **connections between cortices**:

- activation propagates from one field to another (cross-modal communication)
- integration zones receive inputs from several fields and combine them into a
  more abstract representation — the place where the unified experience forms
- **evocation becomes production**: present the stimulus of one modality and
  activation spreads through the learned connections to the others, and if a
  motor cortex exists, memory becomes action — with no rule ever written.

Example:

    >>> c = Cortices(modalities=["visual", "auditory", "motor"], size=8)
    >>> c.stimulus("visual", 4, 4, 1.0)   # the baby sees the father's face
    >>> c.integrate()                     # activation spreads cross-modally
    >>> bool(c.activation("motor").sum() > 0.0)  # the motor cortex vibrates
    True
"""

from __future__ import annotations

import numpy as np

from .field import ConsciousField


class Cortices:
    """A set of specialized fields connected by learned cross-modal bundles."""

    def __init__(self, modalities: list[str] | None = None, size: int = 16) -> None:
        self.modalities = modalities or ["visual", "auditory", "semantic", "motor"]
        self.fields: dict[str, ConsciousField] = {
            m: ConsciousField(size=size) for m in self.modalities
        }
        # Cross-modal bundles: weight from modality i to modality j (learned).
        n = len(self.modalities)
        self.bundles = np.full((n, n), 0.15, dtype=np.float64)
        np.fill_diagonal(self.bundles, 0.0)

    def stimulus(self, modality: str, x: int, y: int, amplitude: float = 1.0) -> None:
        """Drop a stimulus into one cortex (e.g. visual cortex sees a face)."""
        self.fields[modality].stimulus(x, y, amplitude)

    def integrate(self, coupling: float = 0.2) -> None:
        """Propagate activation through the learned bundles (cross-modal call).

        Every cortex sends its activation to the others weighted by the bundle
        strength. Repeating this makes co-active cortices wire together — the
        foundation of every association between senses.

        Args:
            coupling: Propagation gain of the bundles.
        """
        n = len(self.modalities)
        names = self.modalities
        states = [f.grid for f in self.fields.values()]
        for i in range(n):
            for j in range(n):
                if i == j or self.bundles[i, j] <= 0:
                    continue
                contribution = coupling * self.bundles[i, j] * states[j]
                self.fields[names[i]].grid = np.clip(
                    self.fields[names[i]].grid + contribution, 0.0, 1.0
                )
        # Hebb across bundles: co-active cortices strengthen their bundle.
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                corr = float(np.mean(states[i] * states[j]))
                self.bundles[i, j] = min(1.0, self.bundles[i, j] + 0.05 * corr - 0.01)

    def step(self, alpha: float = 0.1) -> None:
        """Diffuse every cortex internally (each field follows its local rule)."""
        for field in self.fields.values():
            field.step(alpha)

    def activation(self, modality: str) -> np.ndarray:
        """Current activation grid of one cortex."""
        return self.fields[modality].grid

    def dream(self, energy: float = 0.01) -> None:
        """Internal thought across all cortices: patterns combining freely."""
        for field in self.fields.values():
            field.dream(energy)

    def surprise(self) -> dict[str, float]:
        """Surprise per cortex — prediction errors that drive learning."""
        out: dict[str, float] = {}
        for name, field in self.fields.items():
            field.predict()
            out[name] = field.surprise()
        return out

    def integrate_probe(self) -> dict[str, float]:
        """Report the state of the integration (for the living background)."""
        return {
            "modalities": self.modalities,
            "energy": {m: float(np.sum(f.grid)) for m, f in self.fields.items()},
            "bundles_mean": float(np.mean(self.bundles)),
        }
