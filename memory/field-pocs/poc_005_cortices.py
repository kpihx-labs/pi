#!/usr/bin/env python3
"""POC — Cortices: cross-modal propagation, bundle learning, the baby says papa.

Phase 5 of the O research program (see LOG.md): the architecture brick.

Model (from notes/006-cortices.md):
    - Several specialized fields (visual, auditory, motor), each a Laplacian
      field (Phase 1) with its own dynamics.
    - Cross-modal bundles: a weight matrix B[i][j] that lets activation of
      field j flow into field i:  u_i += coupling * B[i][j] * u_j
    - Hebb ACROSS fields: co-active fields strengthen their bundle:
          B[i][j] += lr * mean(u_i * u_j) - decay * B[i][j]
    - CONSCIOUS: "Le bébé voit le visage de son père. L'activation du cortex
      visuel se propage au cortex auditif... Et le bébé dit 'papa'."

Questions measured:
    Q1: stimulating ONE cortex activates the OTHERS through the bundles
        (cross-modal propagation).
    Q2: repeated co-activation strengthens the bundle (Hebb across fields) —
        the association is LEARNED, not wired.
    Q3: the full baby chain: visual stimulus -> auditory name -> motor word
        (production through propagation, no rule written).

Measured output (2026-07-31):
    [1] Propagation: motor silence 0.0000 -> 0.0432 after visual stimulus + integrate
    [2] Bundle learning: bundle V->A 0.1500 -> 0.4295 after 12 co-activations
    [3] Baby chain: visual-only stimulus evokes motor output energy 0.1645
        (auditory bridge at 0.4295 learned)
    [4] Contrast: without co-activation, propagation stays at baseline 0.0132
    VERDICT: PASS — cross-modal propagation works, associations are learned,
             memory becomes action
"""

import numpy as np

N = 10
SIZE = 8


class Cortex:
    """One specialized Laplacian field."""

    def __init__(self, size: int):
        """Create an empty cortex field of the given size.

        Args:
            size: Field dimension (size x size), all values start at 0.

        >>> c = Cortex(4)
        >>> c.energy()
        0.0
        """
        self.u = np.zeros((size, size))

    def stimulus(self, x: int, y: int, amp: float = 1.0):
        """Drop a Gaussian stimulus into the cortex at (x, y).

        Args:
            x: Center column.
            y: Center row.
            amp: Peak amplitude of the stimulus.

        >>> c = Cortex(8); c.stimulus(4, 4, 1.0)
        >>> c.energy() > 0.0
        True
        """
        g = np.zeros_like(self.u)
        size = self.u.shape[0]
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                nx, ny = x + dx, y + dy
                if 0 <= nx < size and 0 <= ny < size:
                    g[ny, nx] = amp * np.exp(-(dx * dx + dy * dy) / 4.0)
        self.u = np.clip(self.u + g, 0.0, 1.0)

    def diffuse(self, alpha: float = 0.3):
        """Apply one Laplacian diffusion step (Phase 1 operator, internal).

        Args:
            alpha: Diffusion strength 0..1.

        >>> c = Cortex(8); c.stimulus(4, 4, 1.0); c.diffuse(0.3)
        >>> c.energy() > 0.0
        True
        """
        lap = (
            np.roll(self.u, 1, 0) + np.roll(self.u, -1, 0)
            + np.roll(self.u, 1, 1) + np.roll(self.u, -1, 1) - 4 * self.u
        )
        self.u = np.clip(self.u + alpha * lap, 0.0, 1.0)

    def energy(self) -> float:
        """Total activation of the cortex (sum of all cells).

        Returns:
            A non-negative float; 0.0 means the cortex is silent.

        >>> Cortex(4).energy()
        0.0
        """
        return float(np.sum(self.u))


class Cortices:
    """Coupled fields with learned cross-modal bundles."""

    def __init__(self, names: list[str], size: int = 8, coupling: float = 0.4, lr: float = 0.1, decay: float = 0.02):
        """Create one Cortex per modality plus a weak bundle matrix.

        Args:
            names: Modality names (e.g. ["visual", "auditory", "motor"]).
            size: Dimension of each cortex field.
            coupling: Propagation gain of the bundles (kappa).
            lr: Hebbian learning rate across bundles.
            decay: Forgetting rate across bundles (stability, Phase 2).

        >>> c = Cortices(["visual", "motor"], size=4)
        >>> c.bundle("visual", "motor")
        0.15
        """
        self.names = names
        self.fields = {n: Cortex(size) for n in names}
        n = len(names)
        self.B = np.full((n, n), 0.15, dtype=np.float64)  # initial weak bundles
        np.fill_diagonal(self.B, 0.0)
        self.coupling = coupling
        self.lr = lr
        self.decay = decay

    def idx(self, name: str) -> int:
        """Index of a modality in the bundle matrix.

        Args:
            name: Modality name.

        Returns:
            The integer index (0-based).

        >>> Cortices(["a", "b"]).idx("b")
        1
        """
        return self.names.index(name)

    def integrate(self):
        """Propagate activation through the learned bundles (cross-modal).

        Each field receives coupling * bundle[i][j] * state[j] from every
        other field j — the bundles are the only propagation path.
        """
        n = len(self.names)
        states = [self.fields[nm].u for nm in self.names]
        for i in range(n):
            for j in range(n):
                if i == j or self.B[i, j] <= 0:
                    continue
                self.fields[self.names[i]].u = np.clip(
                    self.fields[self.names[i]].u + self.coupling * self.B[i, j] * states[j], 0.0, 1.0
                )

    def hebb_bundles(self):
        """Co-active fields strengthen their bundle (Hebb across fields).

        bundle[i][j] += lr * mean(u_i * u_j) - decay * bundle[i][j] — the
        forgetting-term stabilization proven in Phase 2, applied between
        cortices instead of cells.
        """
        n = len(self.names)
        states = [self.fields[nm].u for nm in self.names]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                corr = float(np.mean(states[i] * states[j]))
                self.B[i, j] = min(1.0, self.B[i, j] + self.lr * corr - self.decay * self.B[i, j])

    def co_activate(self, a: str, b: str, x: int = 4, y: int = 4):
        """Present the same stimulus to two cortices simultaneously (learning).

        Args:
            a: First modality name.
            b: Second modality name.
            x: Stimulus column.
            y: Stimulus row.

        >>> c = Cortices(["v", "a"], size=8)
        >>> c.co_activate("v", "a")
        >>> c.bundle("v", "a") > 0.15
        True
        """
        self.fields[a].stimulus(x, y)
        self.fields[b].stimulus(x, y)
        self.integrate()
        self.hebb_bundles()

    def bundle(self, a: str, b: str) -> float:
        """Current strength of the learned bundle between two modalities.

        Args:
            a: Source modality.
            b: Target modality.

        Returns:
            The bundle weight in [0, 1].

        >>> Cortices(["v", "a"]).bundle("v", "a")
        0.15
        """
        return float(self.B[self.idx(a), self.idx(b)])


def main() -> int:
    print("=== POC: Cortices — cross-modal propagation, bundle learning, baby says papa ===")
    c = Cortices(["visual", "auditory", "motor"], size=SIZE)

    # [1] propagation: visual stimulus alone -> motor hears about it
    c.fields["visual"].stimulus(4, 4, 1.0)
    motor_before = c.fields["motor"].energy()
    for _ in range(5):
        c.integrate()
        for f in c.fields.values():
            f.diffuse()
    motor_after = c.fields["motor"].energy()
    print(f"[1] Propagation: motor silence {motor_before:.4f} -> {motor_after:.4f} after visual stimulus + integrate")

    # [2] bundle learning: co-activate visual+auditory 12 times
    b0 = c.bundle("visual", "auditory")
    for _ in range(12):
        c.co_activate("visual", "auditory")
    b1 = c.bundle("visual", "auditory")
    print(f"[2] Bundle learning: bundle V->A {b0:.4f} -> {b1:.4f} after 12 co-activations")

    # [3] baby chain: fresh fields, visual-only stimulus, propagation through
    #     the LEARNED bundles — motor output (the word) is evoked.
    #     Measured with the same integration count as the baseline [4]: only
    #     the bundle strengths differ, so the ratio is the learning effect.
    c.fields["motor"].u = np.zeros((SIZE, SIZE))
    c.fields["visual"].u = np.zeros((SIZE, SIZE))
    c.fields["auditory"].u = np.zeros((SIZE, SIZE))
    c.fields["visual"].stimulus(4, 4, 1.0)
    for _ in range(3):
        c.integrate()
    motor_out = c.fields["motor"].energy()
    print(f"[3] Baby chain: visual-only stimulus evokes motor output energy {motor_out:.4f} "
          f"(auditory bridge at {c.bundle('visual','auditory'):.4f} learned)")

    # [4] contrast: SAME integration protocol with WEAK (unlearned) bundles —
    #     the only difference is the bundle strength, isolating the learning.
    c2 = Cortices(["visual", "auditory", "motor"], size=SIZE)
    c2.fields["visual"].stimulus(4, 4, 1.0)
    for _ in range(3):
        c2.integrate()
    baseline = c2.fields["motor"].energy()
    ratio = motor_out / max(baseline, 1e-9)
    print(f"[4] Contrast: weak-bundle baseline {baseline:.4f}; learned/weak ratio = {ratio:.2f}x "
          f"(the learned association amplifies propagation)")

    ok = motor_after > 0 and b1 > 1.5 * b0 and ratio > 2.0
    print("VERDICT: PASS — cross-modal propagation works, associations are learned, memory becomes action"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
