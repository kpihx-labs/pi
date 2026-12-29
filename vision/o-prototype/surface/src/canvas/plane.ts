// The plane — the infinite sheet, zero chrome, two inks.
//
// Renders the Schematic IR on a full-screen canvas: pan/zoom navigation,
// blue human ink, red agent ink, relations, the seal circle, ephemeral
// subtitles, and the living field as the background (the output of Conscious
// IS the sheet). The motor layer runs at 60fps so the sheet is always alive.

import type { Bounds, Entity, IR, OrbState, Relation } from "../types";
import { boundsOf, decimate } from "./seal-gesture";

export const BLUE = "#3b82f6";
export const RED = "#ef4444";
export const INK_PALETTE: Record<string, string> = { blue: BLUE, red: RED };

export interface Viewport {
  x: number; // world x at screen 0,0
  y: number;
  scale: number; // pixels per world unit
}

/** World <-> screen conversion. */
export function worldToScreen(p: { x: number; y: number }, v: Viewport): { x: number; y: number } {
  return { x: (p.x - v.x) * v.scale, y: (p.y - v.y) * v.scale };
}

export function screenToWorld(p: { x: number; y: number }, v: Viewport): { x: number; y: number } {
  return { x: p.x / v.scale + v.x, y: p.y / v.scale + v.y };
}

export interface PlaneOptions {
  canvas: HTMLCanvasElement;
  onStrokeEnd?: (points: { x: number; y: number }[], width: number) => void;
  onSealGesture?: (bounds: Bounds, points: { x: number; y: number }[]) => void;
  onUnseal?: () => void;
  onDwell?: () => void; // idle over the orb → wake it
  onTap?: (point: { x: number; y: number }) => void;
}

export class Plane {
  private ctx: CanvasRenderingContext2D;
  private v: Viewport = { x: -600, y: -400, scale: 1 };
  private strokes: { points: { x: number; y: number }[]; width: number }[] = [];
  private drawing = false;
  private currentPoints: { x: number; y: number }[] = [];
  private fieldGrid: number[][] = [];
  private fieldMax = 1;
  private orb: OrbState = {
    state: "dormant",
    x: 60,
    y: 60,
    radius: 22,
    intensity: 0.3,
    attention: 0,
  };
  private entities: Entity[] = [];
  private relations: Relation[] = [];
  private sealed = false;
  private sealBounds: Bounds | null = null;
  private narration: { text: string; until: number } | null = null;
  private dpr = 1;

  constructor(private opts: PlaneOptions) {
    const ctx = opts.canvas.getContext("2d");
    if (!ctx) throw new Error("canvas 2d context unavailable");
    this.ctx = ctx;
    this.resize();
    window.addEventListener("resize", () => this.resize());
    this.bindPointer();
    // Orb dwell: pointer resting over the orb wakes it.
    opts.canvas.addEventListener("pointermove", (e) => {
      const w = screenToWorld({ x: e.clientX, y: e.clientY }, this.v);
      const ox = this.orb.x;
      const oy = this.orb.y;
      if (Math.hypot(w.x - ox, w.y - oy) < 90 && this.orb.state === "dormant") {
        this.orb.state = "listening";
        opts.onDwell?.();
      }
    });
  }

  // ------------------------------------------------------------ lifecycle
  resize(): void {
    const c = this.opts.canvas;
    this.dpr = window.devicePixelRatio || 1;
    c.width = Math.floor(c.clientWidth * this.dpr);
    c.height = Math.floor(c.clientHeight * this.dpr);
  }

  /** Apply an IR snapshot coming from the engine. */
  applyIR(ir: IR): void {
    this.entities = ir.semantic.entities;
    this.relations = ir.semantic.relations;
    this.sealed = ir.session.phase === "sealed";
    this.sealBounds = ir.session.seal ? ir.session.seal.bounds : null;
    this.orb = { ...this.orb, ...ir.motor.orb };
  }

  /** Apply the conscious field tick (the living background = the field). */
  applyField(grid: number[][]): void {
    this.fieldGrid = grid;
    this.fieldMax = Math.max(0.01, grid.flat().reduce((a, b) => Math.max(a, b), 0));
  }

  showNarration(text: string): void {
    this.narration = { text, until: performance.now() + 6000 };
  }

  setOrb(partial: Partial<OrbState>): void {
    this.orb = { ...this.orb, ...partial };
  }

  // ------------------------------------------------------------- pointer
  private bindPointer(): void {
    const c = this.opts.canvas;
    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId);
      this.drawing = true;
      this.currentPoints = [screenToWorld({ x: e.clientX, y: e.clientY }, this.v)];
    });
    c.addEventListener("pointermove", (e) => {
      if (this.drawing) {
        this.currentPoints.push(screenToWorld({ x: e.clientX, y: e.clientY }, this.v));
      }
    });
    c.addEventListener("pointerup", (e) => {
      if (!this.drawing) return;
      this.drawing = false;
      const w = screenToWorld({ x: e.clientX, y: e.clientY }, this.v);
      // A click without drag = tap (select / wake).
      if (this.currentPoints.length <= 2 && Math.hypot(w.x - this.currentPoints[0].x, w.y - this.currentPoints[0].y) < 12) {
        this.opts.onTap?.(w);
        return;
      }
      // Unseal: tap outside the seal circle while sealed.
      if (this.sealed && this.sealBounds && !this.inside(this.sealBounds, w)) {
        this.opts.onUnseal?.();
        this.currentPoints = [];
        return;
      }
      const { closed, bounds } = this.checkClosed(this.currentPoints);
      if (closed) {
        this.opts.onSealGesture?.(bounds, this.currentPoints);
      } else {
        this.strokes.push({ points: decimate(this.currentPoints, 64), width: 3 });
        this.opts.onStrokeEnd?.(this.currentPoints, 3);
      }
      this.currentPoints = [];
    });
    // Pan with the wheel (and zoom with ctrl+wheel).
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (e.ctrlKey) {
        const factor = e.deltaY > 0 ? 0.9 : 1.1;
        const before = screenToWorld({ x: e.clientX, y: e.clientY }, this.v);
        this.v.scale = Math.max(0.2, Math.min(8, this.v.scale * factor));
        const after = screenToWorld({ x: e.clientX, y: e.clientY }, this.v);
        this.v.x += before.x - after.x;
        this.v.y += before.y - after.y;
      } else {
        this.v.x += e.deltaX / this.v.scale;
        this.v.y += e.deltaY / this.v.scale;
      }
    });
  }

  private checkClosed(points: { x: number; y: number }[]): { closed: boolean; bounds: Bounds } {
    if (points.length < 12) return { closed: false, bounds: boundsOf(points) };
    const b = boundsOf(points);
    const diag = Math.hypot(b.w, b.h) || 1;
    const gap = Math.hypot(points[0].x - points[points.length - 1].x, points[0].y - points[points.length - 1].y);
    return { closed: gap / diag <= 0.25, bounds: b };
  }

  private inside(b: Bounds, p: { x: number; y: number }): boolean {
    return p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h;
  }

  // --------------------------------------------------------------- render
  frame(now: number): void {
    const c = this.opts.canvas;
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, c.clientWidth, c.clientHeight);

    this.drawField(ctx, c.clientWidth, c.clientHeight);
    ctx.save();
    ctx.translate(-this.v.x * this.v.scale, -this.v.y * this.v.scale);
    ctx.scale(this.v.scale, this.v.scale);

    // Seal region highlight.
    if (this.sealed && this.sealBounds) {
      ctx.fillStyle = "rgba(239,68,68,0.06)";
      ctx.fillRect(this.sealBounds.x, this.sealBounds.y, this.sealBounds.w, this.sealBounds.h);
      ctx.strokeStyle = "rgba(239,68,68,0.55)";
      ctx.setLineDash([10, 8]);
      ctx.strokeRect(this.sealBounds.x, this.sealBounds.y, this.sealBounds.w, this.sealBounds.h);
      ctx.setLineDash([]);
    }

    // Relations (arrows) first, under the entities.
    for (const r of this.relations) this.drawRelation(ctx, r);

    // Entities: boxes and labels with rounded corners, strokes raw.
    for (const e of this.entities) this.drawEntity(ctx, e);

    // Current in-progress stroke (blue, the human's ink).
    if (this.currentPoints.length > 1) this.drawStroke(ctx, this.currentPoints, BLUE);

    // Local committed strokes (mirror of what was sent).
    for (const s of this.strokes) this.drawStroke(ctx, s.points, BLUE);

    this.drawOrb(ctx, now);
    ctx.restore();

    // Phase badge + narration (screen space, ephemeral).
    if (this.sealed) {
      ctx.fillStyle = "rgba(239,68,68,0.9)";
      ctx.beginPath();
      ctx.roundRect(c.clientWidth - 150, 18, 132, 34, 10);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "600 14px system-ui";
      ctx.textAlign = "center";
      ctx.fillText("🔒 sealed", c.clientWidth - 84, 41);
    }
    if (this.narration && now < this.narration.until) {
      const alpha = Math.min(1, (this.narration.until - now) / 800);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = "rgba(15,15,20,0.75)";
      ctx.beginPath();
      ctx.roundRect(24, c.clientHeight - 110, Math.min(c.clientWidth - 48, 900), 86, 14);
      ctx.fill();
      ctx.fillStyle = "#eee";
      ctx.font = "500 15px system-ui";
      ctx.textAlign = "left";
      const lines = this.wrapText(this.narration.text, 40);
      lines.slice(0, 3).forEach((ln, i) => ctx.fillText(ln, 44, c.clientHeight - 74 + i * 24));
      ctx.globalAlpha = 1;
    }
  }

  private wrapText(text: string, maxChars: number): string[] {
    const words = text.split(" ");
    const lines: string[] = [];
    let line = "";
    for (const w of words) {
      if ((line + " " + w).length > maxChars) {
        lines.push(line);
        line = w;
      } else {
        line = line ? line + " " + w : w;
      }
    }
    if (line) lines.push(line);
    return lines;
  }

  /** The living background: the Conscious field rendered as heat. */
  private drawField(ctx: CanvasRenderingContext2D, w: number, h: number): void {
    if (this.fieldGrid.length === 0) {
      // Breathing empty sheet: a soft radial gradient, alive.
      const t = performance.now() / 4000;
      const g = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, Math.max(w, h) * 0.7);
      const base = 0.02 + 0.01 * Math.sin(t * 2 * Math.PI);
      g.addColorStop(0, `rgba(30,30,40,${base + 0.02})`);
      g.addColorStop(1, "rgba(16,16,22,1)");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      return;
    }
    // Field heatmap: map the grid onto screen with world pan offset.
    const n = this.fieldGrid.length;
    const cell = Math.max(w, h) / n;
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const val = this.fieldGrid[j][i] / this.fieldMax;
        if (val < 0.02) continue;
        const sx = (i - (this.v.x % 1)) * cell - cell / 2;
        const sy = (j - (this.v.y % 1)) * cell - cell / 2;
        ctx.fillStyle = `rgba(${40 + val * 90},${40 + val * 60},${70 + val * 120},${Math.min(0.5, val * 0.45)})`;
        ctx.fillRect(sx, sy, cell + 1, cell + 1);
      }
    }
  }

  private drawEntity(ctx: CanvasRenderingContext2D, e: Entity): void {
    const color = INK_PALETTE[e.ink] ?? "#888";
    const b = e.bounds;
    ctx.globalAlpha = e.ink === "red" ? 0.92 : 1;
    if (e.kind === "stroke") {
      this.drawStroke(ctx, e.points, color, e.width ?? 3);
      ctx.globalAlpha = 1;
      return;
    }
    ctx.fillStyle = e.ink === "blue" ? "rgba(59,130,246,0.08)" : "rgba(239,68,68,0.08)";
    ctx.strokeStyle = color;
    ctx.lineWidth = e.ink === "red" ? 2 : 1.6;
    ctx.beginPath();
    ctx.roundRect(b.x, b.y, b.w, b.h, 8);
    ctx.fill();
    ctx.stroke();
    if (e.text) {
      ctx.fillStyle = color;
      ctx.font = "500 14px system-ui";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      this.drawWrappedLabel(ctx, e.text, b, color);
    }
    ctx.globalAlpha = 1;
  }

  private drawWrappedLabel(ctx: CanvasRenderingContext2D, text: string, b: Bounds, color: string): void {
    ctx.fillStyle = color;
    ctx.font = "500 13px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const lines = this.wrapText(text, Math.max(10, Math.floor(b.w / 8)));
    const startY = b.y + b.h / 2 - ((lines.length - 1) * 16) / 2;
    lines.slice(0, 4).forEach((ln, i) => ctx.fillText(ln, b.x + b.w / 2, startY + i * 16));
  }

  private drawRelation(ctx: CanvasRenderingContext2D, r: Relation): void {
    const src = this.entities.find((e) => e.id === r.source_id);
    const tgt = this.entities.find((e) => e.id === r.target_id);
    if (!src || !tgt) return;
    const color = INK_PALETTE[r.ink] ?? "#888";
    const s = { x: src.bounds.x + src.bounds.w / 2, y: src.bounds.y + src.bounds.h / 2 };
    const t = { x: tgt.bounds.x + tgt.bounds.w / 2, y: tgt.bounds.y + tgt.bounds.h / 2 };
    ctx.strokeStyle = color;
    ctx.globalAlpha = r.ink === "red" ? 0.85 : 0.9;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(s.x, s.y);
    ctx.lineTo(t.x, t.y);
    ctx.stroke();
    // Arrowhead.
    const ang = Math.atan2(t.y - s.y, t.x - s.x);
    const head = 12;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(t.x, t.y);
    ctx.lineTo(t.x - head * Math.cos(ang - 0.4), t.y - head * Math.sin(ang - 0.4));
    ctx.lineTo(t.x - head * Math.cos(ang + 0.4), t.y - head * Math.sin(ang + 0.4));
    ctx.closePath();
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  private drawStroke(ctx: CanvasRenderingContext2D, points: { x: number; y: number }[], color: string, width = 3): void {
    if (points.length < 2) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.stroke();
  }

  /** The orb — a living presence: eyes, pulse, thought wave, breath. */
  private drawOrb(ctx: CanvasRenderingContext2D, now: number): void {
    const o = this.orb;
    const ox = o.x;
    const oy = o.y;
    const r = o.radius * (1 + 0.03 * Math.sin(now / 900)); // perpetual breath
    const breathe = 0.5 + 0.5 * Math.sin(now / 1600);

    // Glow halo.
    const g = ctx.createRadialGradient(ox, oy, r * 0.2, ox, oy, r * 3.2);
    const glowColor = o.state === "thinking" ? "140,120,255" : o.state === "speaking" ? "255,150,80" : "110,180,255";
    g.addColorStop(0, `rgba(${glowColor},${0.35 + o.intensity * 0.3})`);
    g.addColorStop(1, `rgba(${glowColor},0)`);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(ox, oy, r * 3.2, 0, Math.PI * 2);
    ctx.fill();

    // Body.
    const bodyGrad = ctx.createRadialGradient(ox - r * 0.3, oy - r * 0.3, r * 0.1, ox, oy, r);
    const bodyBright = 0.45 + o.intensity * 0.4 + breathe * 0.12;
    bodyGrad.addColorStop(0, `rgba(${glowColor},${Math.min(1, bodyBright + 0.2)})`);
    bodyGrad.addColorStop(1, `rgba(${glowColor},${Math.max(0.2, bodyBright - 0.3)})`);
    ctx.fillStyle = bodyGrad;
    ctx.beginPath();
    ctx.arc(ox, oy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = `rgba(255,255,255,${0.25 + breathe * 0.2})`;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Eyes: two points — a direction, an attention. They look at the human.
    const look = o.attention * 3;
    const eyeDx = r * 0.28 + look;
    const eyeDy = -r * 0.1;
    const eyeR = r * (o.state === "dormant" ? 0.1 : 0.16);
    ctx.fillStyle = "rgba(10,10,16,0.9)";
    ctx.beginPath();
    ctx.arc(ox - eyeDx, oy + eyeDy, eyeR, 0, Math.PI * 2);
    ctx.arc(ox + eyeDx, oy + eyeDy, eyeR, 0, Math.PI * 2);
    ctx.fill();

    // Thought wave: an inner pulse when thinking.
    if (o.state === "thinking") {
      ctx.strokeStyle = "rgba(255,255,255,0.5)";
      ctx.lineWidth = 1.4;
      for (let k = 0; k < 2; k++) {
        const phase = (now / 500 + k * 0.5) % 1;
        ctx.beginPath();
        for (let a = 0; a <= Math.PI * 2; a += 0.2) {
          const rr = r * (0.55 + 0.35 * phase);
          const px = ox + rr * Math.cos(a);
          const py = oy + rr * Math.sin(a);
          if (a === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
    }
  }
}
