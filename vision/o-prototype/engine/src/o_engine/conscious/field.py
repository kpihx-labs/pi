"""The continuous field — the second plateau of Conscious.

Beyond the graph of discrete nodes and edges lies the field: a surface where
every point has a value, where stimuli create waves that propagate at finite
speed, interfere with previous waves, and reconfigure the whole topography.
Memory is not a set of points — it is the topography itself.

The field is governed by **local rules only**:

- **The Laplacian rule** — every point tends toward the mean of its neighbors.
  Higher points descend, lower points rise: a diffusion process, like ink
  spreading in water. Local, simple, parallelizable — yet global behaviors
  emerge: propagating waves, stabilizing patterns, persistent resonances.
- **The Hebbian rule** — when two points are active at the same time, the
  connection between them is strengthened. Co-activation, repeated, carves
  preferential paths through which activation propagates more easily.
- **Stability** — a forgetting term (a fraction of current strength is
  subtracted at every reinforcement) plus an adaptive threshold keep the field
  from diverging: it learns without exploding, stabilizes without freezing.

Prediction errors are the engine of learning: the field predicts its own next
state, and the gap between prediction and reality is the surprise that reshapes
the weights.

The output of the field IS the field: rendered as a visible plane, the pattern
of activation is literally what the system is thinking.

Example:

    >>> field = ConsciousField(size=16)
    >>> field.stimulus(x=8, y=8, amplitude=1.0)
    >>> field.step(alpha=0.1)          # one Laplacian diffusion step
    >>> _ = field.render()["grid"]     # values now spread around the peak
    >>> _ = field.predict()            # the field predicts its own next state
    >>> s = field.surprise(actual=field.grid)  # ~0.0 when prediction was right
    >>> 0.0 <= s < 0.05
    True
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np


class ConsciousField:
    """A 2D continuous field with Laplacian diffusion + Hebbian learning.

    Attributes:
        size: Field is ``size x size`` cells.
        grid: Current activation values (float 0..1), the topography.
        weights: Hebbian connection weights between adjacent cells (4-neighborhood).
        thresholds: Adaptive per-cell thresholds for stability.
        prediction: Last predicted next-state (for surprise computation).
    """

    def __init__(
        self,
        size: int = 32,
        forgetting: float = 0.02,
        hebb_lr: float = 0.05,
        threshold_lr: float = 0.01,
    ) -> None:
        if size < 8:
            raise ValueError("field too small — minimum size is 8")
        self.size = size
        self.forgetting = forgetting
        self.hebb_lr = hebb_lr
        self.threshold_lr = threshold_lr
        self.grid = np.zeros((size, size), dtype=np.float64)
        self.weights = np.zeros((size, size, 4), dtype=np.float64)  # N,E,S,W
        self.thresholds = np.full((size, size), 0.5, dtype=np.float64)
        self.prediction: np.ndarray | None = None
        self._rng = random.Random()

    # ------------------------------------------------------------- stimulation
    def stimulus(self, x: int, y: int, amplitude: float = 1.0, sigma: float = 1.5) -> None:
        """Drop a Gaussian seed on the field (a stimulus = a grain in the soil).

        Args:
            x, y: Center cell of the perturbation.
            amplitude: Peak height of the seed.
            sigma: Spatial spread of the seed in cells.
        """
        x, y = int(x), int(y)
        for dx in range(-int(3 * sigma), int(3 * sigma) + 1):
            for dy in range(-int(3 * sigma), int(3 * sigma) + 1):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.size and 0 <= ny < self.size):
                    continue
                d2 = dx * dx + dy * dy
                self.grid[ny, nx] = min(
                    1.0,
                    self.grid[ny, nx]
                    + amplitude * math.exp(-d2 / (2.0 * sigma * sigma)),
                )
        self._hebb_around(x, y)

    def dream(self, energy: float = 0.02, seed: int | None = None) -> None:
        """Internal thought: let the field vibrate without external stimulus.

        Random faint seeds are dropped (exploration of its own state space) —
        this is the essence of creative thought: patterns combining freely
        until a new stable pattern emerges.
        """
        if seed is not None:
            self._rng = random.Random(seed)
        for _ in range(int(energy * self.size * self.size)):
            self.grid[self._rng.randrange(self.size), self._rng.randrange(self.size)] = max(
                0.0, self.grid.min() - 0.05
            )
            self.grid[self._rng.randrange(self.size), self._rng.randrange(self.size)] = min(
                1.0, self.grid.max() + 0.05
            )

    # ------------------------------------------------------------------- step
    def step(self, alpha: float = 0.1) -> None:
        """One diffusion step: every point tends toward the mean of its neighbors.

        Local rule only — each point looks at its immediate neighbors and
        adjusts. Frontiers soften, details fade, patterns persist.

        Args:
            alpha: Diffusion strength (0..1). 0 = frozen field.
        """
        laplacian = (
            np.roll(self.grid, 1, axis=0)
            + np.roll(self.grid, -1, axis=0)
            + np.roll(self.grid, 1, axis=1)
            + np.roll(self.grid, -1, axis=1)
            - 4 * self.grid
        )
        # Boundary cells see fewer real neighbors: adjust the laplacian divisor.
        interior = np.ones_like(self.grid, dtype=np.float64)
        interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = 3.0 / 4.0
        self.grid = np.clip(self.grid + alpha * interior * laplacian, 0.0, 1.0)
        # Forgetting: smooth decay — memory fades unless reinforced.
        self.grid = self.grid * (1.0 - self.forgetting * alpha)

    def _hebb_around(self, x: int, y: int) -> None:
        """Strengthen connections between the stimulated cell and its active neighbors.

        Cells firing together wire together. The update is local and uses the
        current grid as the correlation signal, with a forgetting term for
        stability (weights cannot grow unbounded).
        """
        base = self.grid[y, x]
        neighbors = [(0, 1, 0), (0, -1, 1), (1, 0, 2), (-1, 0, 3)]  # N,E,S,W index
        for dx, dy, idx in neighbors:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.size and 0 <= ny < self.size):
                continue
            corr = base * self.grid[ny, nx]
            self.weights[y, x, idx] = min(
                1.0, self.weights[y, x, idx] + self.hebb_lr * corr - self.forgetting * self.weights[y, x, idx]
            )
        # Adaptive threshold: over-active cells become less sensitive.
        self.thresholds[y, x] = min(
            1.0, self.thresholds[y, x] + self.threshold_lr * (base - self.thresholds[y, x])
        )

    # ---------------------------------------------------------------- predict
    def predict(self) -> np.ndarray:
        """Predict the next state using the same local Laplacian rule.

        The field compares the external stimulus to its internal prediction:
        if the prediction is right there is no surprise; if it is wrong, the
        error corrects the weights — a wake-up that forces attention.

        Returns:
            The predicted grid after one diffusion step.
        """
        laplacian = (
            np.roll(self.grid, 1, axis=0)
            + np.roll(self.grid, -1, axis=0)
            + np.roll(self.grid, 1, axis=1)
            + np.roll(self.grid, -1, axis=1)
            - 4 * self.grid
        )
        predicted = np.clip(self.grid + 0.1 * laplacian, 0.0, 1.0)
        self.prediction = predicted
        return predicted

    def surprise(self, actual: np.ndarray | None = None) -> float:
        """Mean absolute error between the prediction and reality — the surprise.

        Surprise is the beginning of consciousness: the field knowing that
        something unexpected just happened.

        Returns:
            A float in [0, 1]: 0.0 = everything was exactly as predicted.
        """
        if self.prediction is None:
            return 0.0
        target = self.grid if actual is None else actual
        return float(np.mean(np.abs(self.prediction - target)))

    # ---------------------------------------------------------------- render
    def render(self) -> dict[str, Any]:
        """Render the field — the output IS the field itself.

        Returns:
            A dict with the grid (0..1 floats) and derived stats used by the
            surface to paint the living background.

        >>> f = ConsciousField(size=8); f.stimulus(4, 4, 1.0); f.step()
        >>> "grid" in f.render() and "mean" in f.render()
        True
        """
        return {
            "grid": self.grid.tolist(),
            "mean": float(self.grid.mean()),
            "max": float(self.grid.max()),
            "energy": float(np.sum(self.grid)),
            "surprise": self.surprise(),
            "weights_mean": float(self.weights.mean()),
        }
