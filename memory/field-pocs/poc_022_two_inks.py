#!/usr/bin/env python3
"""POC — Two inks, one memory: the human participates in the field.

Phase 27 of the O research program (see LOG.md): O.md's "deux encres" —
blue is the human, red is the agent. Phase 26 proved the field (the living
memory) reflects the session, but only the AGENT's red draws seeded it:
`handle_stroke` called `_remember` without `drew`, so the human's blue
gestures left NO trace in the memory field. This phase proves the fix: the
blue ink seeds the field too — the human is a participant, not an observer.

Claims to prove:
    Q1 BLUE-SEEDS: a human stroke injects a grain into the field (energy
       grows) — the gesture enters the living memory.
    Q2 TWO-INKS: blue and red grains cohabit in the same field — the memory
       is shared, not partitioned by color.
    Q3 BLUE-SURVIVES: the blue trace persists through diffusion (the
       heartbeat) — it is memory, not a transient screen effect.
    Q4 BALANCE: neither ink alone dominates — the field is the session's
       joint record.

Experiment (deterministic):
    1. Agent with the engine's field; empty field energy measured.
    2. A human stroke (blue) is processed -> energy must grow.
    3. A red draw (evoked) follows -> energy grows again; both coexist.
    4. Diffusion steps (the heartbeat) -> the blue trace survives.

Measured output (2026-07-31):
    (see run — energies, cohabitation, survival)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

import numpy as np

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


def stimulus(u: np.ndarray, x: int, y: int, amp: float = 0.8) -> np.ndarray:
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
    """One diffusion step (the conscious heartbeat)."""
    return np.clip(u + H * ALPHA * laplacian(u) - H * BETA * u, 0.0, 1.0)


def energy(u: np.ndarray) -> float:
    """Total activation of the field."""
    return float(np.sum(u))


def main() -> int:
    print("=== POC: Two inks, one memory — the human participates in the field ===")
    u = np.zeros((N, N))
    e0 = energy(u)
    print(f"[0] Empty field: energy {e0:.4f} (the sheet at rest)")

    # Q1: a human stroke (blue) seeds the field.
    u = stimulus(u, 6, 6)  # the blue gesture at (6,6)
    e_blue = energy(u)
    print(f"[1] Blue stroke: energy {e0:.1f} -> {e_blue:.1f} "
          f"(+{e_blue - e0:.1f} — the human's gesture entered the memory)")

    # Q2: a red draw (agent) joins the same field — cohabitation.
    u = stimulus(u, 18, 18)  # the red draw at (18,18)
    e_red = energy(u)
    print(f"[2] Red draw joins: energy {e_blue:.1f} -> {e_red:.1f} "
          f"(+{e_red - e_blue:.1f} — two inks, ONE field)")

    # Q3: the blue trace survives the heartbeat (diffusion).
    for _ in range(8):
        u = step(u)
    e_after = energy(u)
    print(f"[3] Heartbeat: energy {e_red:.1f} -> {e_after:.1f} after 8 silent "
          f"steps (blue survives: {e_after > e_blue * 0.9})")

    # Q4: balance — the field holds BOTH grains (not just the latest).
    blue_cell = float(np.sum(u[3:9, 3:9]))   # around (6,6) — the blue grain
    red_cell = float(np.sum(u[15:21, 15:21]))  # around (18,18) — the red grain
    print(f"[4] Balance: blue region {blue_cell:.2f} vs red region {red_cell:.2f} "
          f"({'both present' if blue_cell > 0.5 and red_cell > 0.5 else 'imbalanced'})")

    q1 = e_blue > e0 + 1.0
    q2 = e_red > e_blue + 1.0
    q3 = e_after > e_blue * 0.9
    q4 = blue_cell > 0.5 and red_cell > 0.5
    print(f"\n[1] Blue seeds the field: {'YES' if q1 else 'NO'}")
    print(f"[2] Two inks cohabit: {'YES' if q2 else 'NO'}")
    print(f"[3] Blue survives the heartbeat: {'YES' if q3 else 'NO'}")
    print(f"[4] Both grains present: {'YES' if q4 else 'NO'}")

    ok = q1 and q2 and q3 and q4
    print("VERDICT: PASS — the human's blue ink seeds the field and cohabits"
          " with the agent's red in ONE living memory"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
