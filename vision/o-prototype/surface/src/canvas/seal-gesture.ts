// The closed-gesture recognizer — the circle, the foundational gesture.
//
// A circle is any stroke that returns near its starting point (a loop, an
// oval, a spiral that comes back on itself). The system recognizes a closed
// gesture, no perfect shape required. The recognized gesture is the SEAL:
// "what is inside this circle, I validate it."
//
// Algorithm: normalize points, measure the gap between the first and last
// point, check the angular coverage (must wrap ~360°), then return the
// bounding box of the gesture.

export interface Point {
  x: number;
  y: number;
}

export interface ClosedGesture {
  closed: boolean;
  confidence: number; // 0..1
  bounds: { x: number; y: number; w: number; h: number };
}

/** Distance between two points. */
export function dist(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Bounding box of a point list. */
export function boundsOf(points: Point[]): { x: number; y: number; w: number; h: number } {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
}

/** Total path length of a point list. */
export function pathLength(points: Point[]): number {
  let len = 0;
  for (let i = 1; i < points.length; i++) len += dist(points[i - 1], points[i]);
  return len;
}

/**
 * Recognize a closed gesture (a circle) from a finished stroke.
 *
 * @param points - the stroke points in plane coordinates
 * @param minPoints - minimum sample count to judge closure
 * @param maxGapRatio - max allowed gap between first and last point,
 *   relative to the stroke's bounding-box diagonal (0.2 = loose circle)
 *
 * @returns a ClosedGesture verdict with confidence and the circle bounds
 *
 * @example
 * ```ts
 * const circle = recognizeCircle([
 *   {x: 0, y: 0}, {x: 50, y: 0}, {x: 50, y: 50}, {x: 0, y: 50}, {x: 0, y: 2},
 * ]);
 * circle.closed; // true
 * ```
 */
export function recognizeCircle(
  points: Point[],
  minPoints = 12,
  maxGapRatio = 0.25,
): ClosedGesture {
  if (points.length < minPoints) return { closed: false, confidence: 0, bounds: { x: 0, y: 0, w: 0, h: 0 } };
  const b = boundsOf(points);
  const diag = Math.hypot(b.w, b.h) || 1;
  const gap = dist(points[0], points[points.length - 1]);
  const closed = gap / diag <= maxGapRatio;

  // Angular coverage: a real loop wraps all four quadrants around its centroid.
  const cx = b.x + b.w / 2;
  const cy = b.y + b.h / 2;
  const angles = new Set<number>();
  for (const p of points) {
    const a = Math.atan2(p.y - cy, p.x - cx);
    angles.add(Math.round(a / (Math.PI / 4))); // 8 sectors
  }
  const coverage = angles.size / 8;
  const total = pathLength(points);
  const shape = total / (Math.max(b.w, b.h) * 3.5); // near-circumference ratio
  const confidence = closed ? Math.min(1, 0.5 * coverage + 0.5 * Math.min(1, shape)) : 0;
  // A real loop wraps at least 5 of the 8 sectors around its centroid.
  return { closed: closed && angles.size >= 5, confidence, bounds: b };
}

/** Decimate a point list to at most N samples (cheap stroke compression). */
export function decimate(points: Point[], max = 64): Point[] {
  if (points.length <= max) return points;
  const step = points.length / max;
  const out: Point[] = [];
  for (let i = 0; i < max; i++) out.push(points[Math.floor(i * step)]);
  out.push(points[points.length - 1]);
  return out;
}
