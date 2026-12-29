# O — Architecture

## Principle

O is not a chat, not a diagram generator, not a voice assistant, not a prompt
tool, not a collaborative whiteboard. O is the **shared-plane paradigm**: the
human and the agent coexist in the same visual space, both speak, draw, show
and propose; consent is explicit and gestural (the circle); the agent watches
its own work; nothing is lost (the sheet is memory); nothing is irreversible.

The architecture mirrors the vision in three bodies:

1. **The surface** (`surface/`) — what the human sees and touches: the
   infinite sheet, two inks, the orb, the voice ports, the field view.
2. **The engine** (`engine/`) — what the agent is and becomes: the Schematic
   IR runtime, the seal gate, the witness (visual consciousness), the
   orchestrator, the tools, and Conscious (the living memory).
3. **The protocol** (`schemas/schematic.ir.v1.json` + `CONTRACT.md`) — the
   only thing the human and the agent share: a semantic and spatial state.

## The Schematic IR — four layers

| Layer | Role | Example |
|-------|------|---------|
| session | who speaks, since when, phase | `{"phase":"live"}` |
| semantic | entities + relations, both inks | box "inode" at (80,180) |
| discursive | speech ↔ schema bridge | utterance #2 produced ent_7 |
| motor | positions, velocities, animations, orb | `{"state":"thinking"}` |

Everything the human does modifies the IR; everything the agent does modifies
the IR; the IR alone determines what the sheet displays.

## Engine modules

```
engine/src/o_engine/
├── ir.py           # IR runtime: entities, relations, utterances, invariants
├── seal.py         # SealGate: live/sealed + inside-circle write check
├── witness.py      # visual consciousness: audit → repair → score → narrative
├── agent.py        # orchestrator: understand → act (draw/tool) → witness → remember
├── llm.py          # MiMo adapter (OpenCode Go gateway, OpenAI-compatible)
├── tools/          # fs.list/read (live), fs.write/shell.run (sealed)
├── conscious/
│   ├── field.py    # continuous field: Laplacian + Hebb + stability + surprise
│   ├── graph.py    # 3-layer living graph: ingestion, aging, diffusion, compression, evocation
│   ├── sleep.py    # rest consolidation cycle
│   └── cortex.py   # specialized fields + cross-modal bundles
└── main.py         # FastAPI + WebSocket runtime + conscious heartbeat
```

## Data flow — one voice utterance

```
voice.final ──▶ Agent.handle_voice
                  ├─▶ understand (LLM intent or deterministic planner)
                  ├─▶ act (draw red entities / project fs / call tools)
                  ├─▶ Witness.inspect (audit → repair → quality score)
                  ├─▶ compose spoken narration
                  ├─▶ Conscious: memory.ingest + field.stimulus + field.step
                  └─▶ narrate + ir.snapshot + consciousness.report  ──▶ surface
```

The `conscious.tick` heartbeat runs independently every 2s: the cortices
dream, integrate and diffuse; the field renders its state; the memory reports
its stats — the living background of the sheet is the field itself.

## Seal gate

- `live` — read tools only (`fs.list`, `fs.read`). Write requests are refused
  with an honest spoken explanation.
- gesture `seal.gesture` — phase becomes `sealed`; the seal records its bounds
  and contained entities.
- `sealed` — write tools (`fs.write`, `shell.run`) execute ONLY when the action
  point lies inside the circle. Outside: refused.
- `unseal` — back to `live`, nothing is final.

## LLM mode vs deterministic mode

The engine runs in **LLM mode** when `O_LLM_API_KEY` is set (OpenCode Go,
`mimo-v2.5`): the adapter produces structured intents (`action`, `draw[]`,
`reply`) and the agent materializes them as red-ink entities — the agent draws
real schemas with boxes and arrows, from photosynthesis to inodes.

Without a key, the deterministic planner keeps every capability working:
keyword-driven drawing, filesystem projection, seal discipline, witness,
Conscious.

## Persistence

Conscious state (graph nodes/edges) is persisted via `MemoryGraph.snapshot()`
/ `restore()`; the IR is the live session state. Persistence wiring for the
session store is the next evolution (see TODO).
