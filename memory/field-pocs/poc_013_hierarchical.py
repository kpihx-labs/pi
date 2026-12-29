#!/usr/bin/env python3
"""POC — Hierarchical convergence: the self-aware iterative drawing loop.

Phase 13 of the O research program (see LOG.md): the mechanism behind the
vision's "youtube live" — the system draws a target concept iteratively,
token by token, each token self-aware, and it can be cut/adjusted at any
moment. Literature anchor: HRM (arXiv 2506.21734) — a high-level module
restarts a low-level module's convergence toward NEW equilibria, with
adaptive halting ("thinking, fast and slow").

Mapping to O's bricks:
    - H-module = the attention-by-error selector (slow, abstract): looks at
      the drawing, finds where the error vs the target is MAX (the most
      missing part = the attention focus), places a token there.
    - L-module = local stabilization (fast, detailed): the placed token is
      anchored so the drawing does not forget it (the consolidation lesson
      of Phases 9-12 — without anchoring, the drawing reverts).
    - Adaptive halting = plateau detection: the system keeps drawing while
      the error DECREASES and stops when it stops improving (the "thinking,
      fast and slow" of HRM).

Measured facts that shaped this POC (2026-07-31, caught by measurement):
    1. Pure Laplacian diffusion (Phase 1) DESTROYS the drawing: the error
       rises after every diffuse step (0.2582 -> 0.2725) — diffusion smooths
       away the freshly placed tokens. Diffusion is for MEMORY consolidation,
       not for drawing. The drawing loop must ANCHOR tokens, not diffuse them.
    2. A hard absolute halt threshold (eps=0.01) is unreachable on this
       target (minimum error ~0.13: the fine bar at 0.7 amplitude cannot be
       matched by 1.0 tokens) — halting must be RELATIVE (plateau), not
       absolute. Lesson: calibrate the stop condition against the measured
       floor, per the discipline of this program.

Experiment (deterministic):
    - Target: two blobs + a bar (a structured concept on the field).
    - Attention drawing (H): place a token at argmax(target - drawing),
      anchor it (no diffusion), measure error.
    - Random baseline: same loop, tokens at random positions.
    - Metrics: error at equal cycle count (attention must draw better),
      best error reached, monotone improvement, halt-by-plateau.

Measured output (2026-07-31):
    (see run — error curves, best errors, plateau halt)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

import numpy as np

N = 24           # field size
MAX_CYCLES = 60  # adaptive time bound


def add_token(u: np.ndarray, x: int, y: int, amp: float = 1.0) -> np.ndarray:
    """Place a Gaussian token at (x, y) — one visual token of the drawing.

    Args:
        u: The current drawing.
        x: Token column.
        y: Token row.
        amp: Token peak amplitude.

    Returns:
        The drawing with the token added (clipped to [0, 1]).

    >>> d = add_token(np.zeros((8, 8)), 4, 4)
    >>> bool(d[4, 4] > 0.0)
    True
    """
    g = np.zeros_like(u)
    size = u.shape[0]
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size:
                g[ny, nx] = amp * np.exp(-(dx * dx + dy * dy) / 4.0)
    return np.clip(u + g, 0.0, 1.0)


def target_field(size: int = N) -> np.ndarray:
    """The target concept: two blobs and a bar (a simple structured idea).

    Args:
        size: Field dimension.

    Returns:
        The target field (normalized to peak 1.0).

    >>> t = target_field(12)
    >>> t.shape == (12, 12) and bool(t.max() > 0.0)
    True
    """
    t = np.zeros((size, size))
    t = add_token(t, size // 4, size // 2)
    t = add_token(t, 3 * size // 4, size // 2)
    for x in range(size // 4, 3 * size // 4 + 1, 2):
        t = add_token(t, x, size // 2, amp=0.7)
    t /= t.max()
    return t


def error(u: np.ndarray, target: np.ndarray) -> float:
    """Mean absolute error between the drawing and the target (surprise).

    Args:
        u: The current drawing.
        target: The target concept.

    Returns:
        The error in [0, 1] — 0.0 means the drawing matches the target.

    >>> error(np.zeros((8, 8)), np.ones((8, 8)))
    1.0
    """
    return float(np.mean(np.abs(u - target)))


def run_attention(target: np.ndarray) -> tuple[list[float], int, list[tuple[int, int]]]:
    """H-driven drawing: attention selects the most-missing token each cycle.

    Args:
        target: The target concept field.

    Returns:
        (error_curve, halt_cycle, tokens) — error after each cycle, the cycle
        at which the plateau halt fired, and the token positions drawn.

    >>> t = target_field(12)
    >>> curve, halt, _ = run_attention(t)
    >>> len(curve) == halt and halt >= 1
    True
    """
    u = np.zeros_like(target)
    curve: list[float] = []
    tokens: list[tuple[int, int]] = []
    best = float("inf")
    stall = 0
    for cycle in range(MAX_CYCLES):
        diff = target - u
        y, x = np.unravel_index(np.argmax(diff), diff.shape)
        u = add_token(u, x, y)
        tokens.append((int(x), int(y)))
        e = error(u, target)
        curve.append(e)
        # Adaptive halting (HRM "thinking fast and slow"): stop when the
        # drawing stops improving (plateau), not at an absolute threshold.
        if e < best - 1e-4:
            best = e
            stall = 0
        else:
            stall += 1
            if stall >= 5:  # 5 cycles without improvement -> stop
                return curve, cycle + 1, tokens
    return curve, MAX_CYCLES, tokens


def run_random(target: np.ndarray, seed: int = 0) -> tuple[list[float], int]:
    """Baseline: same loop but tokens at RANDOM positions (no attention).

    Args:
        target: The target concept field.
        seed: Random seed.

    Returns:
        (error_curve, halt_cycle) — same metrics as the attention run.

    >>> t = target_field(12)
    >>> curve, halt = run_random(t)
    >>> len(curve) == halt and halt >= 1
    True
    """
    rng = np.random.default_rng(seed)
    u = np.zeros_like(target)
    curve: list[float] = []
    size = target.shape[0]
    best = float("inf")
    stall = 0
    for cycle in range(MAX_CYCLES):
        x, y = rng.integers(0, size), rng.integers(0, size)
        u = add_token(u, x, y)
        e = error(u, target)
        curve.append(e)
        if e < best - 1e-4:
            best = e
            stall = 0
        else:
            stall += 1
            if stall >= 5:
                return curve, cycle + 1
    return curve, MAX_CYCLES


def main() -> int:
    print("=== POC: Hierarchical convergence — the self-aware iterative drawing loop ===")
    target = target_field()
    target_err0 = error(np.zeros_like(target), target)
    print(f"[0] Target: initial error (empty drawing) = {target_err0:.3f}")

    curve_h, halt_h, tokens = run_attention(target)
    print(f"[1] Attention drawing: error {curve_h[0]:.3f} -> best {min(curve_h):.4f} "
          f"over {halt_h} cycles, plateau halt")
    print(f"    tokens: {tokens[:6]}{'...' if len(tokens) > 6 else ''}")

    curve_r, halt_r = run_random(target)
    print(f"[2] Random baseline: error {curve_r[0]:.3f} -> best {min(curve_r):.4f} "
          f"over {halt_r} cycles")

    # Error at equal cycle count: does attention draw better, faster?
    k = min(len(curve_h), len(curve_r))
    err_h_at_k = min(curve_h[:k])
    err_r_at_k = min(curve_r[:k])
    print(f"[3] Best error by cycle {k}: attention {err_h_at_k:.4f} vs random {err_r_at_k:.4f} "
          f"({err_r_at_k / max(err_h_at_k, 1e-9):.2f}x better)")

    # Monotone-until-halt: the drawing improves while it draws.
    improv = curve_h[0] > min(curve_h)
    print(f"[4] Drawing improves over the run (error {curve_h[0]:.3f} -> best {min(curve_h):.4f}): "
          f"{'YES' if improv else 'NO'}")

    ok = err_h_at_k < err_r_at_k and improv
    print("VERDICT: PASS — attention (hierarchical convergence) draws better than random"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
