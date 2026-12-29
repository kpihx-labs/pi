# foundations/o-protocol.md — the O protocol, from Live to shared plane

> Unified English distillation of the O vision, the Live physics notebooks, and the wire/IR
> contract. This is a *protocol*, not an application: it can live in a browser, a native client,
> a mixed-reality headset or an embedded surface. Runnable implementation:
> [`../vision/o-prototype/`](../vision/o-prototype/README.md).

---

## 1. The dissatisfaction and the paradigm shift

Chat is a 1970s terminal disguised as a conversation: you type a question, receive a block of
text, refine, receive another block. The medium is the problem, not the answer quality. You spend
your time *describing* what you want instead of *showing* it, *drawing* it, *building it together*
in a shared space. Humans solving hard problems take a sheet, draw boxes and arrows, circle what
matters, connect what was separate, erase and restart. **Thought is spatial before it is verbal;
language and syntax come after the first visual movement.**

O is the **shared-plane paradigm**, distinct from the three that preceded it:

| Paradigm | Human role | Machine role | Limit |
|---|---|---|---|
| Terminal | operator who knows the syntax | obedient slave | excludes everyone who does not speak the code |
| Graphical | user navigating designer-built metaphors | pre-built environment | bounded by what was anticipated |
| Conversational | client stating needs in natural language | simulated interlocutor | no shared space, no visual memory, no direct manipulation |
| **Shared plane (O)** | **collaborator who proposes, draws, validates** | **collaborator who complements, replies, audits** | **two visually distinct but symmetric contributions on one sheet** |

Trust is not implicit: it is built by the gesture of the circle. Transparency is the visibility of
all contributions on the plane. Responsibility is the evidence of who did what — blue ink and red
ink. Nothing is lost (the sheet is memory); nothing is irreversible (the seal can be undone).

---

## 2. The sheet, the two inks, the voice

- **The sheet**: infinite, borderless, zoomable, pannable. **Zero chrome** — no toolbar, menu,
  search field, history panel or settings button. On arrival a soft living background breathes
  slowly and a small luminous presence waits; no tutorial, no manual.
- **Two inks**: **blue is the human's** (strokes, boxes, arrows, annotations), **red is the
  agent's**. They coexist on the same plane, never blend, and interact: the agent links its red
  boxes to the human's blue boxes; the human moves, edits or deletes red marks and the agent
  understands why. The color distinction is the foundation of provenance and trust.
- **Voice-first**: speaking is the default action, continuous, with no wake word and no push-to-
  talk. A turn may be a question, an instruction, a proposal, a validation ("yes, that's it"),
  a vocal gesture ("circle that", "cancel the seal"), or silence. Everything is interpreted in
  the context of what is on the sheet and what has already happened — **the sheet is memory**,
  there is no "new conversation" that resets it. The agent replies with a voice that has timbre,
  rhythm, intonation, pauses and emphasis; it speaks a response, not a read-out.
- **Secondary text**: ephemeral subtitles appear while the agent speaks and vanish; no message
  history to scroll. Typing is an exception: say "I want to write", a temporary field appears,
  you type, it disappears. Text is a label or subtitle serving the visual, never its replacement.
- **The orb**: a small luminous circle, no face or avatar — a presence. It turns toward the human
  while listening, pulses with the voice, animates in harmony while speaking, sends an inner wave
  while thinking, tilts interrogatively when unsure, recedes into the background when the sheet
  is dense, and breathes micro-oscillations even in complete silence. You do not talk to a tool;
  you talk to a presence.

---

## 3. The circle: the founding gesture and consent boundary

A closed gesture around a zone of the plane — a loop, oval, or returning spiral; perfection is
irrelevant. It means: *"what is inside this circle, I validate. On this, we agree. This, I give
permission to execute."* The circle precedes language, writing, the thumbs-up and the heart: it
is humanity's first gesture of approval, made the system's fundamental trust mechanism.

Two phases, separated by the circle:

| Phase | Trigger | Read tools | Write / execute tools | Reversibility |
|---|---|---|---|---|
| **live** | session start, or `unseal` | available (`fs.list`, `fs.read`, web/navigation) | refused with an honest spoken explanation | nothing written |
| **sealed** | `seal.gesture` with bounds | available | enabled **only if the action point lies inside the circle** | undo anytime: gesture, "cancel the seal", click outside |

**Seal gate invariant:** no executor side effect until `phase == sealed` **AND** the action point
is inside the circle bounds. Every result — read or write — returns to the *plane*, beside what is
already there, never to a terminal or separate notification. The seal is never final unless the
human wants it to be.

---

## 4. The agent watches itself draw (the Witness)

Generative systems are blind draftsmen: they emit an image and ship it. O inspects its own work
after every modification (spoken, drawn, or agent-produced):

1. boxes must not overlap (illegibility),
2. every arrow must point to an existing entity (no orphan relations),
3. arrow orientation must be coherent,
4. labels must not overflow their containers,
5. overall layout must remain readable.

On a defect it repairs — nudge overlapping boxes, delete orphan arrows, resize overflowing labels
— then **looks again** and finally reports honestly, in voice: *"I looked at what I drew. I saw a
problem of overlap. I repaired it. The visual quality score is 0.98."* **The human never receives
a schema the agent has not looked at.** Spatially clean is not enough: the *semantic witness*
checks each drawn relation against what the system knows from its ingested books and removes only
what is unknown (`../memory/FIELD_SYNTHESIS.md`, phases 18–19, 22).

---

## 5. The Schematic IR — the only shared state

The human and the agent share no natural language and no UI stack; they share a semantic and
spatial state, **`schematic.ir.v1`**. Every human act mutates the IR, every agent act mutates the
IR, and the IR alone determines what the sheet displays. Four layers:

| Layer | Contents | Example |
|---|---|---|
| **session** | who speaks, domain, elapsed time, phase (`live`/`sealed`), active seal | `{"phase":"live"}` |
| **semantic** | entities (`box`, `arrow`, `label`, `stroke`, `circle`, `image`, `note`) with bounds, text, ink (`blue`=human, `red`=agent); relations with source/target/kind/ink | box `inode` at (80,180) |
| **discursive** | utterances ↔ entities they produced or referenced; current focus | utterance #2 produced `ent_7` |
| **motor** | animations (`entity_id` → target bounds, easing), orb state (`dormant`/`listening`/`thinking`/`speaking`/`unsure`/`merged`) | `{"state":"thinking"}` |

Wire contract (`CONTRACT.md` in the prototype): JSON over WebSocket, UTF-8, English keys, integer
`t_ms` server timestamps, typed IDs (`sess_*`, `ent_*` blue, `ag_*` red, `st_*`, `rel_*`, `utt_*`,
`seal_*`, `mem_*`, `con_*`). Client messages: `ping`, `voice.final`, `stroke.end`, `seal.gesture`,
`unseal`, `ir.get`, plus protocol extensions `knowledge.ingest`, `book.ingest`, `entity.move`,
`entity.relabel`. Server messages: `session.start`, `ir.snapshot`, `phase`, `narration`,
`consciousness.report` (`aware`, `score`, `issues`, `repairs`), `conscious.tick` (field grid, mean,
surprise, cortices, memory stats).

One utterance flows: `voice.final` → `understand` (LLM structured intent or deterministic planner)
→ `act` (red-ink entities / filesystem projection / tool) → `Witness.inspect` → compose narration →
`Conscious` ingest + field stimulus + step → emit `narrate` + `ir.snapshot` + `consciousness.report`.
`conscious.tick` runs independently (2 s heartbeat): the sheet's living background *is* the field.
Engine runs in **LLM mode** when an API key is present (structured intents, richer pedagogical
schematics) and in **deterministic mode** otherwise; every capability works in both.

---

## 6. Learning, teaching, and a session's chronology

O finds its most natural expression in learning — but serves any human intention. Understanding
means building a mental schema: connecting unknown concepts to known ones, seeing structure before
vocabulary. The agent does not dictate a course; it proposes, draws, links, questions, nuances:
**problem first, why before how, intuition before the name, discovery before the lesson**. A
session respects pauses, hesitations, backtracking and lateral exploration; the sheet keeps the
whole path.

A measured chronology: arrive on the breathing sheet → say "I'd like to understand how a
filesystem works" → boxes appear (disk, partition, inode, directory, file) with arrows, while the
voice explains in sync → point at a box ("what's that?") → highlight and explain → "draw a
concrete example" → the inode opens into numbered blocks, pointers, links → draw your own blue box
("what if two files point to the same data?") → the agent links it and the concept of hard link
appears → circle part of the tree to seal → "list the real structure of this folder" → command
executes (inside the circle only), results land on the sheet beside the conceptual schema →
compare theory with reality, circle a folder to explore, leave and return tomorrow; everything is
still there.

**What O is not:** not a chat (no message stack; the plane persists, not the exchanges), not a
diagram generator (no exportable static image; a modifiable living workspace), not a voice
assistant (voice is a channel, the shared plane is the foundation), not a prompt tool, not a
multi-user whiteboard (a *singular colloquium*: one human and one agent), not a web application
(the protocol is incarnation-agnostic).

---

## 7. From Live to O — the continuous-field notebooks

**Live** was O's first partial incarnation, in scientific teaching: the human speaks a learning
intention, the agent answers with a living animated visual experience synchronized to its voice,
on one zero-chrome page. Live proved voice + animated visual beats text + static image, and
established the three-layer clock contract — **slow semantics (Scene IR + patches, ~1–5 Hz),
fast motor (~60 Hz interpolation, pointer, camera, idle motion), and one Conductor timeline binding
phonemes ↔ beats ↔ subtitles**. What Live lacked: the second ink (no co-creation), the circle (no
consent gate), the Witness (no visual self-audit), and the sheet as a universal workspace. **O is
Live plus those four missing pieces.**

The three R&D notebooks explored a deeper, physics-first substrate that informed O's design:

1. **Continuous latent field (Notebook 01).** Replace double tokenization (human thought → text →
   discrete tokens) with a dynamic topological latent field $\mathcal{H}_t$ driven by gesture
   (tactile trajectories) and prosody (STFT frequencies), rendered at 30+ FPS. The initial grid
   discretization of Fokker–Planck / Wasserstein gradient flow
   $\partial_t\rho = \nabla\!\cdot(\rho\nabla V + \rho\int\nabla W\rho) + \beta\Delta\rho$
   (drift toward input, relational memory kernel, entropy/diffusion) was **rejected by
   measurement**: a $64\times64$ 2D grid costs $4\,096$ points, and $d=10$ would demand $64^{10}
   \approx 10^{18}$ — the curse of dimensionality — plus artificial rigid boundaries and a
   conflation of conceptual topology with screen geometry.
2. **Particles + active inference (Notebook 02).** Discretize the *measure*, not space:
   $\rho \approx \frac{1}{N_p}\sum_i\delta(z-z_i)$, with coupled Langevin SDEs, cost
   $O(N_p\cdot d)$ independent of dimension, open geometry, and KDE/metaball projection to screen.
   Touch acts as a localized Gaussian potential well; voice modulates the diffusion temperature
   $\beta(t) = \beta_0 + k_1 E_{audio}$ (loud voice → exploration / gas, silence → crystallize /
   exploit) and resonates with synaptic weights. Friston's expected free energy
   $G_\tau = \underbrace{\mathbb{E}[D_{KL}(q(s_\tau|o_\tau)\|p(s_\tau|o_\tau))]}_{\text{epistemic
   (explore)}} - \underbrace{\mathbb{E}[\ln p(o_\tau)]}_{\text{pragmatic (exploit)}}$ makes
   exploration and exploitation two faces of one functional, not an $\varepsilon$-greedy switch.
   Two-timescale sedimentation: ms-level kinematic flow, long-term fossilization of repeated paths.
   Open stability questions: confinement against voice-driven thermal dispersion; instant phase
   transition on interruption ("silence!").
3. **SDF membranes & metacontrol (Notebook 03).** Screen as a signed distance field from
   metaball influence $I(x,t)=\sum_i\exp(-\|x-y_i\|^2/2\sigma_v^2)$, $f = I_{threshold}-I$:
   organic coalescence and topology changes with no `if/else` over primitives. A single WebGL
   fragment shader can evaluate it at 60 FPS. **Self-modeling appears here as visual
   metacontrol**: a dispersed particle cloud yields a flat, blurry membrane (hesitation); a
   converged cloud yields sharp, luminous contours (certainty). The system's doubt is visible in
   its own surface.

**Pragmatic POC scope and epistemic tests** (from the Live design study): controlled ODE
$\mathbf{h}_{t+\Delta t}=\mathbf{h}_t+\Delta t(\tanh(\mathbf{W}_t\mathbf{h}_t)+\mathbf{B}\mathbf{u}_t)$
with $\mathbf{u}_t\in\mathbb{R}^{34}$ (2D pointer + 32 STFT coefficients), latent
$\mathbf{h}_t\in\mathbb{R}^{256}$, sparse $\mathbf{W}_t\in\mathbb{R}^{256\times256}$, C++/WebSockets
client over shared-memory IPC with a JAX/Diffrax engine; target global latency <50 ms and human
preemption <100 ms. Two rupture tests: **acoustic preemption** ("stop": velocity field zero in
<30 ms, elastic stase, no reset) and **tactile topological completion** (three drawn points
pulled into a triangle by the epistemic term, with no textual command to "draw a triangle").
Critical risks: **energy explosion** when Hebbian self-excitation pushes the spectral radius
$\rho(\mathbf{W}_t)>1$ (saturation to white screen → orthogonal projection / HLOP confinement);
**modal dissociation** (voice and visual disagree → strict phase coupling in the ODE solver).
Topological invariants: non-contradiction as an infinite local energy barrier, and a dynamical
relational metric. The honest conclusion of the notebooks: a living system needs an innate
structural skeleton (continuity, symmetry, scale invariance) — *not* a *tabula rasa*, and *not*
a frozen pretrained encoder. Exploration + exploitation are inseparable, and time is part of the
state, not an external loop counter.

**What survived into O:** zero chrome, voice + gesture as primary input, active inference
(unifying Law 1's exploration/exploitation), the two-clock separation, preemption/barge-in,
self-observation as a visible signal, and the living field as the sheet's background. What was
superseded: pixel-level continuous generation as the control language, replaced by the measured,
training-free **Schematic IR + symbolic tokens + Witness + living field** stack documented in
[`conscious-field.md`](conscious-field.md) and [`../memory/FIELD_SYNTHESIS.md`](../memory/FIELD_SYNTHESIS.md).
