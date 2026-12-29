# O — CONTRACT

> Source of truth for transports and payloads. Tests enforce drift.

## Metadata

| Field | Value |
|-------|-------|
| `schema_version` | `schematic.ir.v1` |
| `contract_version` | `1.0.0` |

## Conventions

- Time: `t_ms` integer milliseconds on server messages.
- IDs: `sess_*`, `ent_*` (blue), `ag_*` (red), `st_*`, `rel_*`, `utt_*`, `seal_*`, `mem_*`, `con_*`.
- JSON on WebSocket; UTF-8. English keys, French content (the colloquium language defaults to `fr`).
- **Seal gate:** no executor side effect until `phase == sealed` AND the action point lies inside the circle bounds.

## HTTP

| Method | Path | Response |
|--------|------|----------|
| GET | `/health` | `{"status":"ok","service":"o-engine","mode":"llm|deterministic","memory":{...}}` |
| GET | `/config` | `engine_mode`, `projector_root`, `ws_path` |

## WebSocket `/ws`

### Client → server

```json
{ "type": "ping" }
```

```json
{ "type": "voice.final", "text": "..." }
```

```json
{ "type": "stroke.end", "stroke_id": "st_x", "points": [{"x":0,"y":0}], "width": 3 }
```

```json
{ "type": "seal.gesture", "bounds": {"x":0,"y":0,"w":100,"h":100}, "points": [...] }
```

```json
{ "type": "unseal" }
```

```json
{ "type": "ir.get" }
```

### Server → client

```json
{ "type": "session.start", "session_id": "sess_x", "schema_version": "schematic.ir.v1", "phase": "live" }
```

```json
{ "type": "ir.snapshot", "ir": { ...Schematic IR v1, 4 layers... } }
```

```json
{ "type": "phase", "value": "live" | "sealed", "seal": {...} }
```

```json
{ "type": "narration", "text": "...", "speak": true }
```

```json
{ "type": "consciousness.report", "aware": true, "score": 0.98, "issues": [], "repairs": [] }
```

```json
{ "type": "conscious.tick", "field": {"grid": [[...]], "mean": 0.1, "surprise": 0.0}, "cortices": {...}, "memory": {"nodes": 6, "layers": {...}} }
```

## Schematic IR — four layers

1. **session** — who, which phase (live/sealed), since when, the active seal.
2. **semantic** — entities (box, arrow, label, stroke, circle, image, note) with bounds, text, ink (blue=human, red=agent); relations with source/target/kind/ink.
3. **discursive** — utterances mapped to the entities they produced or referenced; the current focus.
4. **motor** — animations (entity_id → target bounds, easing), the orb state (dormant/listening/thinking/speaking/unsure/merged).

See `schemas/schematic.ir.v1.json` for the full JSON Schema.

## Conscious — living memory

| Module | Role |
|--------|------|
| `conscious/field.py` | Continuous field: Laplacian diffusion, Hebbian learning, forgetting + adaptive threshold, prediction/surprise |
| `conscious/graph.py` | 3-layer graph: ingestion, edges by semantic fingerprint, importance/urgency, aging, diffusion, compression, evocation |
| `conscious/sleep.py` | Rest consolidation: aging → diffusion → compression |
| `conscious/cortex.py` | Specialized fields (visual, auditory, semantic, motor) + learned cross-modal bundles + integration |

## Ports (local)

| Service | Port |
|---------|------|
| engine | 8100 |
| surface | 5180 |
| chrome CDP (E2E) | 9222 |
