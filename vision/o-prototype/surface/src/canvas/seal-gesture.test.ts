import { expect, test } from "bun:test";
import { boundsOf, decimate, recognizeCircle } from "./seal-gesture";

/** Build a dense closed loop around a rectangle (like a real pointer stroke). */
function denseLoop(w: number, h: number, samples = 48): { x: number; y: number }[] {
  const pts: { x: number; y: number }[] = [];
  for (let i = 0; i < samples; i++) {
    const t = (i / samples) * Math.PI * 2;
    pts.push({ x: (w / 2) * (1 + Math.cos(t)), y: (h / 2) * (1 + Math.sin(t)) });
  }
  return pts;
}

test("recognizeCircle returns closed=false for a short open stroke", () => {
  const stroke = [
    { x: 0, y: 0 },
    { x: 10, y: 10 },
    { x: 20, y: 5 },
    { x: 30, y: 20 },
    { x: 40, y: 35 },
    { x: 60, y: 30 },
    { x: 70, y: 50 },
    { x: 80, y: 60 },
    { x: 100, y: 70 },
    { x: 110, y: 80 },
    { x: 130, y: 90 },
    { x: 150, y: 100 },
    { x: 180, y: 110 },
  ];
  const g = recognizeCircle(stroke, 12);
  expect(g.closed).toBe(false);
});

test("recognizeCircle detects a hand-drawn loop", () => {
  const loop = denseLoop(200, 200);
  const g = recognizeCircle(loop);
  expect(g.closed).toBe(true);
  expect(g.confidence).toBeGreaterThan(0);
  expect(g.bounds.w).toBeCloseTo(200, 0);
  expect(g.bounds.h).toBeCloseTo(200, 0);
});

test("recognizeCircle computes the exact bounds of the gesture", () => {
  const loop = denseLoop(100, 80);
  const g = recognizeCircle(loop);
  expect(g.closed).toBe(true);
  expect(g.bounds.w).toBeCloseTo(100, 0);
  expect(g.bounds.h).toBeCloseTo(80, 0);
  expect(g.bounds.x).toBeCloseTo(0, 0);
  expect(g.bounds.y).toBeCloseTo(0, 0);
});

test("decimate keeps first and last points and caps the count", () => {
  const pts = Array.from({ length: 200 }, (_, i) => ({ x: i, y: i * 2 }));
  const out = decimate(pts, 64);
  expect(out.length).toBe(65);
  expect(out[0]).toEqual(pts[0]);
  expect(out[out.length - 1]).toEqual(pts[199]);
});

test("boundsOf handles empty and single-point lists", () => {
  expect(boundsOf([])).toEqual({ x: Infinity, y: Infinity, w: -Infinity, h: -Infinity });
  expect(boundsOf([{ x: 5, y: 7 }])).toEqual({ x: 5, y: 7, w: 0, h: 0 });
});
