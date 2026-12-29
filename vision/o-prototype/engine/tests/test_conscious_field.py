"""Tests for the Conscious living field — Laplacian diffusion + Hebb + surprise."""

import numpy as np

from o_engine.conscious.field import ConsciousField


def test_stimulus_creates_peak():
    """A stimulus drops a localized energy seed on the field."""
    field = ConsciousField(size=16)
    field.stimulus(8, 8, 1.0)
    assert field.grid[8, 8] > 0.5
    assert field.grid[2, 2] == 0.0


def test_laplacian_diffuses():
    """The Laplacian rule spreads the peak toward the mean of its neighbors."""
    field = ConsciousField(size=16, forgetting=0.0)
    # Point stimulus: one hot cell, empty surroundings (pure diffusion test).
    field.grid[8, 8] = 1.0
    peak_before = field.grid[8, 8]
    right_neighbor_before = field.grid[8, 9]
    field.step(alpha=0.3)
    assert field.grid[8, 8] < peak_before  # the peak descends
    assert field.grid[8, 9] > right_neighbor_before  # the neighbor rises


def test_forgetting_term_fades_unreinforced_memory():
    """Without reinforcement, memory fades — the forgetting term keeps it stable."""
    field = ConsciousField(size=16, forgetting=0.2)
    field.stimulus(8, 8, 1.0)
    for _ in range(50):
        field.step(alpha=0.2)
    assert field.grid.max() < 0.5  # the trace dissolved over time


def test_hebbian_weights_grow_between_coactive_cells():
    """Cells firing together wire together (Hebb) — with stability cap."""
    field = ConsciousField(size=16, hebb_lr=0.5, forgetting=0.0)
    field.stimulus(8, 8, 1.0)  # stimulates center and its neighbors together
    w = float(field.weights[8, 8, 0]) + float(field.weights[8, 8, 1])
    assert w > 0.0
    assert float(np.max(field.weights)) <= 1.0  # never diverges


def test_prediction_and_surprise():
    """The field predicts its own next state; surprise is the prediction error."""
    field = ConsciousField(size=16)
    field.stimulus(8, 8, 1.0)
    field.predict()
    assert field.surprise(actual=field.grid) < 0.05  # near-zero when prediction matches


def test_dream_keeps_field_alive():
    """Internal thought: the field vibrates even without external stimulus."""
    field = ConsciousField(size=16)
    field.dream(energy=0.05, seed=7)
    assert float(np.sum(field.grid)) > 0.0


def test_render_shape():
    """The output IS the field: render returns the grid + derived stats."""
    field = ConsciousField(size=8)
    field.stimulus(4, 4, 1.0)
    field.step()
    r = field.render()
    assert r["grid"] and len(r["grid"]) == 8
    assert "mean" in r and "max" in r and "surprise" in r
