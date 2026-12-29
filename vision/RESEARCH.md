# vision/: research — real-time visual state

> Synthesis of the visual SOTA, the Scene IR contract, and the honest post-mortem
> of the first live prototype attempt. 100% agnostic: no product brand, personal
> domain, or private path. Complements [IDEAS.md](IDEAS.md) and the schematic IR
> schema in [o-prototype/schemas/schematic.ir.v1.json](o-prototype/schemas/schematic.ir.v1.json).

---

## 1. Real-time visual SOTA: four paradigms (2024-2026)

The thesis of this pole: **text is metadata (subtitles); the primary channel is a
time-indexed visual state co-evolving with speech under one master clock.** No
single generative model currently satisfies that contract for exact, editable,
multi-minute conceptual explanation. The production-grade answer is a **split
brain**: a cortex that plans *what should be seen next*, a conductor that binds
phonemes, beats and captions on one timeline, and a deterministic motor that
renders state transitions.

| Paradigm | Representative systems | Latency | Visual semantics | Role |
| --- | --- | --- | --- | --- |
| **A. Streaming omni LLMs** | Qwen2.5-Omni, InteractiveOmni, ROMA, Stream-Omni, ELLSA, AR-Omni, Gemini Live, OpenAI Realtime | ~300-800 ms speech | Strong dialogue and stream alignment; no native rigorous visuals | **Dialogue layer only** (ears, mouth, tool router) |
| **B. World models / JEPA** | V-JEPA 2, LeWorldModel (LeWM), Causal-JEPA | ~1 s planning | Latent situation dynamics, not lesson scenes | **Learner-state prediction** (confusion, surprise, readiness, branching), never pixel rendering |
| **C. Joint AV diffusion** | LiveTalk, Hallo-Live, OmniForcing, VTutor, U-Mind | 0.3-1 s first frame; ~20-25 FPS | Lip-sync, gesture, persona; weak on symbolic structure | **Optional persona shell**, never the explanation engine |
| **D. Programmatic neuro-symbolic / code-as-visual + master clock** | Manim CE, reactive-manim, EfficientManim, D3/SVG/WebGL, DSL + verifier (CogApp-style moves, TMK/Ivy, KG grounding) | 100 ms-2 s state updates; batch for full video | **Best**: checkable, editable, persistent spatial world | **Core motor** |

### Why world models are not renderers

A world model learns a compact representation of how situations evolve so an
agent can predict, plan and detect surprise **in representation space**, without
generating consumer-facing pixels at each step. V-JEPA 2 (latent video
prediction for planning), LeWorldModel (pixel JEPA with anti-collapse
regularization) and Causal-JEPA (object-level masking for counterfactual
reasoning) point at the same architectural role: a module over **pedagogical
state embeddings** (dialogue turns, check results, interaction events, scene
graph diff magnitude) that predicts learner confusion and recommends *when to
branch, repeat, re-visualize or change representation*. Rendering exact
diagrams, invariants or proof layout remains symbolic and deterministic.

### Why "LLM + render later" fails

| Symptom | Root cause |
| --- | --- |
| Voice / image desync | Independent generators (LLM -> TTS -> video render) with **no shared timeline**; each stage optimizes its own latency |
| Visuals do not live-evolve | LLMs emit discrete text/code chunks, not a **continuous state machine**; pixels and video are batch artifacts |
| Uncanny or mathematically wrong output | Pixel and avatar models optimize appearance, not pedagogical semantics (structure, invariants, proof steps) |
| High latency | Full video render (seconds to minutes) cannot track conversational turn-taking (<500 ms perceived reactivity) |
| No world persistence | Storyboard -> image-per-beat -> stitch is a slideshow; cross-fades between stills do not manipulate objects in shared space |

Two clocks make the difference. Humans do not redesign a concept every 16 ms:
**semantic beats (0.5-5 Hz)** change *what* the scene means, while the **motor
clock (30-60 Hz)** continuously changes *how* it moves (interpolation, easing,
spring physics, pointer and camera motion, idle breathing). Motion is always
alive even when semantics lag; it never waits for a batch job.

Anti-patterns to refuse explicitly: LLM emits images per answer; MP4 playback
under TTS; rebuilding an entire animation per question; a single model emitting
"video tokens"; no motor layer (fade between static states); TTS scheduled
before the timeline is fixed. Export-quality batch rendering (Manim) is a
**side-plane polish compiler fed by the same IR**, never the runtime loop.

Latency budget that the split architecture makes achievable: partial ASR
100-300 ms, intent + compact plan 200-600 ms, validation 5-20 ms, motor start
<50 ms (loop already running), visible state change <800 ms from end of user
phrase, full morph 1-3 s interpolated and synced to speech.

---

## 2. Scene IR: four-layer specification

**Scene IR** is the canonical semantic, spatial and temporal state of an
explanation: the explicit mental diagram, the contract between brain modules,
and a continuously patchable working surface of understanding. It is neither a
PNG/MP4, nor raw renderer code per turn, nor a chat message with Markdown, nor
pixel latents. Layers 1-3 are LLM-proposed then system-normalized; layer 4 is
engine-owned. This is the same four-layer shape as the schematic IR v1 of the O
protocol (session · semantic · discursive · motor).

```text
L4  MOTOR STATE (engine)      60 Hz, procedural, never generated per frame
L3  DISCOURSE BINDINGS        Conductor + pedagogy: focus, stress, subtitle refs
L2  SEMANTIC SCENE GRAPH      LLM-proposed, validated: entities, relations, invariants
L1  SESSION & PEDAGOGY META   scope, learner model, capability, timing, version
```

| Layer | Contents | Owner |
| --- | --- | --- |
| **L1 — Session meta** | `session_id`, domain, pedagogy move, formalism phase, known concepts, confusion tags, explicit capability/scope self-model, `ir_version`, coordinate frame | Runtime + pedagogy |
| **L2 — Semantic scene graph** | Typed `entities` (axes, plots, vectors, regions, equation blocks, labels, camera, group, spatial pointer), `relations` (anchored, derived_from), checkable `invariants`, `focus_stack` | LLM proposes; normalizer enforces stable IDs, payload caps, schema + domain validators, rejects renderer-specific code |
| **L3 — Discourse bindings** | `utterance_plan_id`, speech text + phoneme alignment reference, timed `bindings` (interval -> focus entities, motor hint, subtitle id), `beats` (pedagogical intentions carrying IR patches) | Conductor |
| **L4 — Motor state** | `frame`, `tau_ms`, per-entity runtime `pos`, `vel`, `reveal_progress`, mode, target, camera `zoom`/`pan`, procedural `idle_energy`, `breath_phase` | Renderer, by interpolation and procedural rules between beats |

**Patches, not rewrites.** The planner emits RFC 6902 JSON Patch or typed
semantic ops (`set_focus`, `show`/`hide`, `morph_entity`, `attach_pointer`,
`camera_move`, `assert_invariant`, `branch_scene`) carrying a `base_version`.
On interruption the Conductor freezes the current motor state and applies the
new patch from the current version or forks a branch. Persistence of entities
plus a continuous motor plus a pointer/camera as gesture proxies produce the
feeling of a "hand in shared space" without a human avatar; prosody energy
(audio RMS, phoneme stress) modulates pulse amplitude.

**Honest scope self-model.** Before entering an explanation, the system checks
whether the domain, depth, entity vocabulary and pedagogy adapter are actually
supported, and says so plainly when they are not. Confidence theater is an
anti-pattern, as is rendering a plausible but wrong figure.

**Backend-agnostic IR, two compilers.** The same IR drives a live
SVG/D3/Canvas/WebGL renderer on the hot path and an asynchronous Manim export
compiler on a side plane. Nothing blocking ever enters the utterance -> first
visual response loop.

### Thin real-time hot path

```text
user event
  -> SessionRuntime
  -> ONE LLM call: compact VisualPlan JSON
       (intent, direction, scene_brief, entities, relations,
        motions, narration, next_move, confidence)
  -> deterministic Scene IR normalizer / validator (fast, capped)
  -> Conductor schedule (deterministic, single master clock)
  -> WebSocket / stream events -> 60 Hz local renderer
```

Discipline:

- **One LLM call on the default hot path** keeps latency measurable; no critic
  or repair agent unless quality forces it, because extra hops break real-time feel.
- **The renderer never decides.** It accepts or refuses a patch cheaply;
  whether to show is the arbiter's call (see [IDEAS.md](IDEAS.md)).
- **Constrain output shape, not imagination.** The LLM proposes objects,
  relations, motions and reveal timing from V1; it is not replaced by keyword
  classification, topic taxonomies, long capability IDs, or giant decision JSON.
- **Provider boundary is replaceable:** `LearningIntent -> VisualPlan` behind a
  uniform interface, with an instant local draft fallback for dev and outages.
- **Side planes only** for heavy tools (search, file access, export, Manim
  polish), future chain extensions, tool-augmented reasoning and learner-state
  world-model updates. They never sit inside the utterance -> first visual loop.

---

## 3. Post-mortem: the first live V1 prototype attempt

An early product prototype implemented the split-brain intuition (light agentic
chain, `VisualPlan` -> Scene IR -> Canvas2D loop, Conductor, presence layers,
layout modes) **before** the core laws of π were mature. Its value was real: it
proved that a 60 Hz deterministic motor plus one LLM call can feel alive, and
it produced the 4-layer Scene IR specification and the thin hot path above. Its
failure mode is equally instructive and is why no shipped product was carried
forward.

| Mistake | Consequence | Law it violated |
| --- | --- | --- |
| **Monolithic product framing** — a separate named application with its own capability registry, pedagogy FSM, visual archetypes, provider keys and release cadence, built ahead of π's core | Architecture became template-bound before the shared arbiter, clock and stream semantics existed; later LLM-native requirements had to be bolted onto a rigid shell | π is **100% stream, 100% live**: one living state from second zero, no phase gate, no product-shaped detour |
| **Rigid hardcoded visual archetypes** — finite engine-owned grammars that every plan had to select, with fixed slot names and a small closed catalog | Visual reasoning collapsed into slot-filling; novel concepts were forced into predefined shapes; renderer hints became a topic taxonomy in disguise | **Zero hand-tuned constants, thresholds or hand-set values in any decision path**; visual decisions are learned and corrected one case at a time, not styled by developer opinion |
| **Unresolved decision ownership** — provider-specific mission prompts and static layout presets deciding salience, timing and revelation | A developer implicitly decided what was worth showing and for how long; no self-observing loop to catch a late or unnecessary visual | **Self-observing Witness**: look -> repair -> re-look -> narrate; every visual decision is auditable and correctable in place |
| **Presence and layout treated as VNext polish** — three visual layers (ambient field, audio-reactive presence face, Scene IR field) and five layout modes documented but not wired into the shared plane | Conversation warmth and visual explanation were split across two lifecycles instead of one continuous field | The surface is the state; the agent retreats, never disappears |

**What was salvaged and where it lives now.** The valid engineering core
(4-layer Scene IR, patch-based updates, two-clock split, one-call hot path,
backend-agnostic IR, honest scope self-model) is synthesized into this document
and [IDEAS.md](IDEAS.md). The agentic coexistence protocol (shared plane, two
inks, voice-first, circle-as-seal, Witness, schematic IR v1) lives in
[o-prototype/](o-prototype/README.md). The retired prototype itself, its
product repository and its deployment surface are gone: **no second
implementation, no separate product, one clock contract owned by π.**

---

## 4. Open questions

- **Who owns the clock?** If the Conductor is authoritative for both voice and
  motion, TTS scheduling and the visual timeline are one architectural decision.
- **What is the form of a correction?** How a human labels "too late",
  "nothing was needed here", or "wrong figure for this sentence" without
  hand-tuned constants remains deliberately undecided; the clock contract and
  the Witness loop are the invariants around it.
- **What is the minimal proof?** One spoken sentence and one Scene IR patch
  moving on the same clock, with no styling and no polish.
- **Where does learner-state prediction attach?** A JEPA-style module over IR
  graph embeddings and learner state is a plausible side-plane candidate once
  real session traces exist; it must never become the renderer.

---

## 5. Selected bibliography (public research)

- World models: V-JEPA 2 (`ai.meta.com/research/vjepa/`), LeWorldModel (`le-wm.github.io`), Causal-JEPA (arXiv:2602.11389).
- Streaming / unified multimodal: Qwen2.5-Omni (arXiv:2503.20215), Stream-Omni (arXiv:2506.13642), InteractiveOmni (arXiv:2510.13747), ELLSA (arXiv:2510.16756), ROMA (arXiv:2601.10323), AR-Omni (arXiv:2601.17761), OmniVIVO, Chameleon (arXiv:2405.09818), Transfusion (arXiv:2408.11039), U-Mind (arXiv:2602.23739).
- Joint AV / avatar: LiveTalk (arXiv:2512.23576), Hallo-Live (arXiv:2604.23632), OmniForcing (arXiv:2603.11647), VTutor (arXiv:2505.06676).
- Neuro-symbolic / pedagogy: Tutorly CogApp DSL (arXiv:2405.12946), Ivy TMK-constrained generation (arXiv:2511.20942), LLM + KG in education survey (Springer 2026).
- Programmatic visuals: Manim CE (`docs.manim.community`), reactive-manim, EfficientManim, VideoGraph.
