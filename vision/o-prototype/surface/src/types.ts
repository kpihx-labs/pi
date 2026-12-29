// Shared types between the surface and the engine (mirrors Schematic IR v1).

export interface Bounds {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type Ink = "blue" | "red";

export interface Entity {
  id: string;
  kind: "box" | "arrow" | "label" | "stroke" | "circle" | "image" | "note";
  ink: Ink;
  bounds: Bounds;
  text: string | null;
  points: { x: number; y: number }[];
  width: number | null;
  style: Record<string, unknown>;
  properties: Record<string, unknown>;
  created_at: number;
  modified_at: number;
}

export interface Relation {
  id: string;
  source_id: string;
  target_id: string;
  kind: string;
  ink: Ink;
  label: string | null;
  created_at: number;
}

export interface OrbState {
  state: "dormant" | "listening" | "thinking" | "speaking" | "unsure" | "merged";
  x: number;
  y: number;
  radius: number;
  intensity: number;
  attention: number;
}

export interface IR {
  schema_version: string;
  session: {
    session_id: string;
    phase: "live" | "sealed";
    started_at: number;
    language: string;
    last_activity_at: number;
    seal: {
      id: string;
      sealed_at: number;
      bounds: Bounds;
      contained_entity_ids: string[];
    } | null;
  };
  semantic: { entities: Entity[]; relations: Relation[] };
  discursive: { utterances: { id: string; role: string; text: string; at: number }[]; focus: string | null };
  motor: {
    animations: { entity_id: string; to: Bounds; duration_ms: number; easing: string }[];
    orb: OrbState;
  };
}

export interface ConsciousTick {
  type: "conscious.tick";
  field: { grid: number[][]; mean: number; max: number; energy: number; surprise: number; weights_mean: number };
  cortices: { modalities: string[]; energy: Record<string, number>; bundles_mean: number };
  memory: { nodes: number; edges: number; layers: Record<string, number>; mean_strength: number };
}

export interface Narration {
  type: "narration";
  text: string;
  speak: boolean;
}

export interface ConsciousnessReport {
  type: "consciousness.report";
  aware: boolean;
  score: number;
  issues: { kind: string; entity_id: string; severity: number; detail: string; pair_id?: string }[];
  repairs: { kind: string; entity_id: string; dx?: number; dy?: number; new_w?: number }[];
  narrative: string;
}

export type ServerMessage =
  | { type: "session.start"; session_id: string; schema_version: string; phase: string }
  | { type: "ir.snapshot"; ir: IR }
  | { type: "phase"; value: "live" | "sealed"; seal?: unknown; error?: string }
  | { type: "pong"; t_ms: number }
  | { type: "error"; error: string }
  | ConsciousTick
  | Narration
  | ConsciousnessReport;

export type ClientMessage =
  | { type: "ping" }
  | { type: "stroke.end"; stroke_id: string; points: { x: number; y: number }[]; width: number }
  | { type: "seal.gesture"; bounds: Bounds; points: { x: number; y: number }[] }
  | { type: "voice.final"; text: string }
  | { type: "unseal" }
  | { type: "ir.get" };
