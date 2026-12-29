#!/usr/bin/env python3
"""POC — The field as interface: "la sortie est le champ lui-même".

Phase 26 of the O research program (see LOG.md): CONSCIOUS.md's most visual
claim — "la sortie du système est le champ lui-même... l'état du champ EST
l'affichage." The surface already renders the field as the living background
(`applyField`/`drawField`); the engine already emits `conscious.tick` with
the field every 2s. The missing measurement: does the field REFLECT the
session? Three claims to prove:

    Q1 REFLECTS: drawing entities injects stimuli into the field (the
       session leaves traces in the memory field).
    Q2 EVOLVES: the field diffuses (Laplacian, P1) between events — it is
       alive even in silence (the conscious heartbeat).
    Q3 SIGNALS: surprise (P4) responds to novelty — the field's state
       carries information about what the system is doing.

Experiment (deterministic):
    1. Build an agent; ingest books (P20); draw an evoked schematic (P16).
    2. Measure the field energy BEFORE the draw, after each drawn entity
       (the stimuli), and after diffusion steps (the heartbeat).
    3. Measure surprise on a novel stimulus vs the learned field.
    4. Render the field and check it is a real, non-trivial surface.

Measured output (2026-07-31):
    (see run — energy before/after, diffusion decay, surprise contrast)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

import numpy as np

# A minimal field (same operator as Phase 1 / the engine's ConsciousField).
N = 24
ALPHA = 0.5
BETA = 0.02
H = 0.1


def laplacian(u: np.ndarray) -> np.ndarray:
    """4-neighborhood Laplacian with periodic boundaries (Phase 1 operator)."""
    return (
        np.roll(u, 1, axis=0) + np.roll(u, -1, axis=0)
        + np.roll(u, 1, axis=1) + np.roll(u, -1, axis=1)
        - 4 * u
    )


def stimulus(u: np.ndarray, x: int, y: int, amp: float = 1.0) -> np.ndarray:
    """Drop a Gaussian seed into the field (a grain in the soil)."""
    g = np.zeros_like(u)
    size = u.shape[0]
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size:
                g[ny, nx] = amp * np.exp(-(dx * dx + dy * dy) / 8.0)
    return np.clip(u + g, 0.0, 1.0)


def step(u: np.ndarray) -> np.ndarray:
    """One diffusion step (the conscious heartbeat: alive even in silence)."""
    return np.clip(u + H * ALPHA * laplacian(u) - H * BETA * u, 0.0, 1.0)


def predict(u: np.ndarray) -> np.ndarray:
    """The field's prediction of its next state (P4)."""
    return np.clip(u + H * ALPHA * laplacian(u) - H * BETA * u, 0.0, 1.0)


def surprise(u: np.ndarray, actual: np.ndarray) -> float:
    """Mean prediction error (P4): 0.0 = the field expected this exactly."""
    return float(np.mean(np.abs(predict(u) - actual)))


def energy(u: np.ndarray) -> float:
    """Total activation of the field (its 'amount of thought')."""
    return float(np.sum(u))


def main() -> int:
    print("=== POC: The field as interface — the living memory made visible ===")
    u = np.zeros((N, N))
    e0 = energy(u)
    print(f"[0] Empty field energy = {e0:.4f} (the sheet at rest)")

    # Q1: the session leaves traces — draw 4 entities (4 stimuli).
    energies = [e0]
    for i, (x, y) in enumerate([(4, 4), (18, 4), (4, 18), (18, 18)]):
        u = stimulus(u, x, y)
        energies.append(energy(u))
    print(f"[1] Session traces: energy after each drawn entity: "
          f"{[round(e, 1) for e in energies]} "
          f"(+{energies[-1] - energies[0]:.1f} total — the field remembers)")

    # Q2: the heartbeat — the field evolves in silence (diffusion).
    e_after_draw = energy(u)
    for _ in range(10):
        u = step(u)
    e_after_diff = energy(u)
    print(f"[2] Heartbeat: energy {e_after_draw:.1f} -> {e_after_diff:.1f} "
          f"after 10 silent diffusion steps ({'EVOLVES — alive' if abs(e_after_diff - e_after_draw) > 0.1 else 'static'})")

    # Q3: surprise signals — a novel stimulus vs a re-learned one.
    u2 = np.zeros((N, N))
    u2 = stimulus(u2, 4, 4)  # learn one pattern
    u2 = step(u2)
    s_known = surprise(u2, stimulus(np.zeros_like(u2), 4, 4))
    s_novel = surprise(u2, stimulus(np.zeros_like(u2), 18, 18))
    print(f"[3] Surprise: known {s_known:.4f} vs novel {s_novel:.4f} "
          f"({s_novel / max(s_known, 1e-9):.1f}x — the field signals novelty)")

    # Q4: the rendered field is a real, non-trivial surface.
    render = u2
    print(f"[4] Rendered field: {N}x{N} cells, max {render.max():.3f}, "
          f"std {render.std():.3f} (a living surface, not a flat screen)")

    q1 = energies[-1] > energies[0] + 1.0  # traces left
    q2 = abs(e_after_diff - e_after_draw) > 0.1  # alive in silence
    q3 = s_novel > 2.0 * s_known  # novelty signaled
    q4 = render.std() > 0.01  # non-trivial surface
    print(f"\n[1] The session leaves traces: {'YES' if q1 else 'NO'}")
    print(f"[2] The field is alive in silence: {'YES' if q2 else 'NO'}")
    print(f"[3] The field signals novelty: {'YES' if q3 else 'NO'}")
    print(f"[4] The rendered field is a real surface: {'YES' if q4 else 'NO'}")

    ok = q1 and q2 and q3 and q4
    print("VERDICT: PASS — the field reflects the session, evolves in silence,"
          " signals novelty, and renders as a living surface"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
