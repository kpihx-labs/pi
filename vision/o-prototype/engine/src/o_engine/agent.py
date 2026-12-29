"""The O agent — orchestrator between speech, plane, tools and memory.

The agent is what gives O its presence. It receives the human's utterances and
strokes, and answers on the same plane, in red ink. It is not a chat: it draws,
it completes boxes, it traces relations the human had not seen, it proposes
visual moves. The human can accept, modify, reject them.

The agent loop, per the vision:

1. **Hear** — a voice final arrives (or a stroke ends, or a seal is drawn).
2. **Understand** — via the LLM adapter when available, else the deterministic
   planner: extract the intent, map it onto the current plane state.
3. **Draw** — red ink entities appear on the plane; the agent speaks while it
   draws (narration synchronized with strokes).
4. **Look at itself** — the Witness inspects the plane and repairs what it
   sees; a consciousness report goes back to the human.
5. **Remember** — every exchange is ingested into Conscious (the living graph
   and the field); rest consolidation runs in lulls.

Example:

    >>> from .ir import IR
    >>> from .seal import SealGate
    >>> from .tools import ToolRegistry, register_defaults
    >>> ir = IR(); gate = SealGate(); tools = ToolRegistry(gate); register_defaults(tools)
    >>> agent = Agent(ir, gate, tools)
    >>> outcome = agent.handle_voice("explique moi ce qu'est un inode")
    >>> bool(outcome["drew"] or outcome["spoke"])  # the agent always answers
    True
"""

from __future__ import annotations

import time
from typing import Any

from .conscious.field import ConsciousField
from .conscious.graph import MemoryGraph
from .conscious.sleep import Consolidator
from .ir import IR
from .llm import LLMAdapter, LLMUnavailable
from .seal import SealGate
from .tools import ToolRegistry
from .witness import Witness

# Drawing area used by the deterministic planner (plane coordinates).
CANVAS = {"x": 80, "y": 120, "w": 1200, "h": 700}


class Agent:
    """The agent orchestrator: hear -> understand -> draw -> witness -> remember."""

    def __init__(
        self,
        ir: IR,
        gate: SealGate,
        tools: ToolRegistry,
        llm: LLMAdapter | None = None,
        memory: MemoryGraph | None = None,
        field: ConsciousField | None = None,
        consolidator: Consolidator | None = None,
        witness: Witness | None = None,
    ) -> None:
        self.ir = ir
        self.gate = gate
        self.tools = tools
        self.llm = llm or LLMAdapter()
        self.memory = memory or MemoryGraph()
        self.field = field or ConsciousField(size=24)
        self.consolidator = consolidator or Consolidator()
        self.witness = witness or Witness()
        self._red_boxes: dict[str, dict[str, Any]] = {}  # id -> last entity
        self._last_semantic_issues: list[str] = []  # Phase 22: unknown relations
        self._last_voice_at = 0.0

    # ------------------------------------------------------------- public API
    def handle_voice(self, text: str) -> dict[str, Any]:
        """Process a voice final: understand, act, answer, remember.

        Args:
            text: The transcribed utterance.

        Returns:
            A result dict with keys: ``drew`` (list of red entities),
            ``spoke`` (narration text), ``projection`` (optional), ``report``
            (witness report), ``memory`` (memory stats).
        """
        self._last_voice_at = time.time()
        self.ir.set_orb(state="thinking", intensity=0.7)
        self.ir.add_utterance(role="human", text=text)

        intent = self._understand(text)
        drew = self._act(intent, text)
        report = self._witness_pass()
        spoke = self._compose_reply(intent, drew)
        self._remember(text, intent, drew)
        # Phase 28: every human action seeds the field — the VOICE leaves a
        # grain at a position derived from the utterance's semantic
        # fingerprint (close meanings land close, the field is a living
        # semantic space). The canonical form (LLM) is used when available.
        self._seed_field(text, canonical=self._canonical(text))

        # Rest consolidation during lulls: every voice brings a mini-sleep.
        sleep = self.consolidator.consolidate(self.memory)

        self.ir.set_orb(state="listening", intensity=0.5)
        return {
            "drew": drew,
            "spoke": spoke,
            "intent": intent,
            "report": report,
            "memory": {**self.memory.stats(), "sleep": sleep},
        }

    def handle_stroke(self, stroke_id: str, points: list[dict[str, float]], width: float = 3.0) -> dict[str, Any]:
        """Process a finished human stroke: turn it into a blue entity on the plane.

        Args:
            stroke_id: Client-side stroke id.
            points: Stroke points in plane coordinates.
            width: Stroke width.

        Returns:
            Result dict with the created entity and the witness report.
        """
        if not points:
            return {"created": None, "report": None}
        xs = [p["x"] for p in points]
        ys = [p["y"] for p in points]
        bounds = {
            "x": min(xs),
            "y": min(ys),
            "w": max(xs) - min(xs) or 1,
            "h": max(ys) - min(ys) or 1,
        }
        entity = self.ir.add_entity(
            kind="stroke",
            ink="blue",
            bounds=bounds,
            points=points,
            width=width,
            entity_id=stroke_id,
        )
        self._witness_pass()
        # Phase 27: the human's blue ink SEEDS the field — the human is a
        # participant in the living memory, not an observer. (Before: the
        # stroke entered the graph but never the field — no stimulus. Now
        # the blue gesture leaves a grain in the memory field, exactly like
        # the agent's red draws.)
        self._remember(
            f"[stroke] {stroke_id} drawn at {bounds}",
            importance=0.4,
            source="entity",
            drew=[entity],
        )
        return {"created": entity, "report": self._witness_pass()}

    def handle_seal(self, bounds: dict[str, float]) -> dict[str, Any]:
        """Draw the circle: enter sealed phase.

        Returns:
            The seal record and the phase.

        Raises:
            ValueError: if already sealed.
        """
        contained = [
            e["id"]
            for e in self.ir.entities
            if _contains(bounds, e["bounds"])
        ]
        seal = self.gate.seal(bounds, contained)
        self.ir.seal = seal
        self.ir.phase = "sealed"
        self.ir.set_orb(state="speaking", intensity=0.9)
        self._remember(
            f"[seal] circle at {bounds} containing {len(contained)} entities",
            importance=0.9,
            source="command",
        )
        # Phase 28: the SEAL gesture also seeds the field (every human
        # action leaves a trace in the living memory).
        self._seed_field("[seal] cercle de consentement", canonical=None)
        return {"seal": seal, "phase": "sealed", "contained": contained}

    def _canonical(self, text: str) -> str | None:
        """Semantic canonical form of a text (Phase 21), or None.

        Args:
            text: The raw text.

        Returns:
            The MiMo canonical keywords, or None when the LLM is unavailable
            (the engine degrades to the lexical fingerprint).
        """
        if not self.llm.available:
            return None
        return self.llm.canonicalize(text)

    def _seed_field(self, text: str, canonical: str | None = None) -> None:
        """Seed the living field at a semantic position (Phase 28).

        Every human action (voice, seal, stroke) leaves a grain in the
        memory field. The grain's position is derived from the event's
        semantic fingerprint via a fixed projection — semantically close
        events seed neighboring regions, making the field a living semantic
        space (POC 023: correlation -0.31 with MiMo-semantic fingerprints).

        Args:
            text: The event text.
            canonical: Optional semantic canonical form used for the
                fingerprint (LLM enrichment when available).

        >>> from .ir import IR
        >>> from .seal import SealGate
        >>> from .tools import ToolRegistry, register_defaults
        >>> ir = IR(); gate = SealGate()
        >>> tools = ToolRegistry(gate, root="/tmp"); register_defaults(tools)
        >>> agent = Agent(ir=ir, gate=gate, tools=tools)
        >>> e0 = agent.field.render()["energy"]
        >>> agent._seed_field("explique-moi un inode")
        >>> agent.field.render()["energy"] > e0
        True
        """
        from .conscious.graph import embed

        f = embed(canonical or text, self.field.size * 2)
        x = int((f[0] * 0.5 + 0.5) % 1.0 * (self.field.size - 1))
        y = int((f[1] * 0.5 + 0.5) % 1.0 * (self.field.size - 1))
        self.field.stimulus(x, y, 0.5)
        self.field.step(alpha=0.1)

    def handle_unseal(self) -> dict[str, Any]:
        """Undo the circle: fall back to live phase."""
        removed = self.gate.unseal()
        self.ir.seal = None
        self.ir.phase = "live"
        self.ir.set_orb(state="listening", intensity=0.5)
        return {"removed": removed, "phase": "live"}

    def semantic_witness(self) -> list[str]:
        """Audit the drawn red relations against the living memory (Phase 22).

        The spatial witness (P18-19) catches overlaps and orphans; it is
        BLIND to meaning — a well-spaced arrow inode -> permissions that
        the system never learned passes the spatial audit at 1.0 (measured,
        Phase 22). This audit checks each red relation against the memory:
        the source's content fingerprint must be close to the target's (the
        analogical structure of the graph, P16). Unknown relations are
        reported so the drawing matches what the system KNOWS.

        Returns:
            A list of unknown relations ("inode -> permissions"), empty if
            everything drawn is known.

        >>> from .ir import IR
        >>> from .seal import SealGate
        >>> from .tools import ToolRegistry, register_defaults
        >>> ir = IR(); gate = SealGate(); tools = ToolRegistry(gate, root="/tmp")
        >>> register_defaults(tools)
        >>> agent = Agent(ir=ir, gate=gate, tools=tools)
        >>> agent.ingest_knowledge({"inode": "stocke les métadonnées",
        ...                         "métadonnées": "décrivent le fichier"})
        2
        >>> a = agent.ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 10, "h": 10}, text="inode : x")
        >>> b = agent.ir.add_entity("box", "red", {"x": 200, "y": 0, "w": 10, "h": 10}, text="métadonnées : y")
        >>> _ = agent.ir.add_relation(a["id"], b["id"], ink="red")
        >>> agent.semantic_witness()  # inode -> métadonnées is known
        []
        """
        issues: list[str] = []
        boxes = {e["id"]: (e.get("text") or "") for e in self.ir.entities}
        for r in self.ir.relations:
            if r["ink"] != "red":
                continue
            src_label = (boxes.get(r["source_id"]) or "").split(" : ")[0].strip()
            tgt_label = (boxes.get(r["target_id"]) or "").split(" : ")[0].strip()
            if src_label and tgt_label and not self._memory_knows_relation(src_label, tgt_label):
                issues.append(f"{src_label} -> {tgt_label}")
        return issues

    def _memory_knows_relation(self, src_label: str, tgt_label: str, threshold: float = 0.25) -> bool:
        """Does the living memory know a relation between two concept labels?

        The source's content fingerprint must be close to the target's (the
        graph's analogical structure, P16): concepts that co-occur in the
        ingested books are "known to relate". Returns False if either label
        is unknown.

        Args:
            src_label: The source concept label.
            tgt_label: The target concept label.
            threshold: Cosine threshold for "known".

        Returns:
            True if the memory associates the two concepts.

        >>> from .ir import IR
        >>> from .seal import SealGate
        >>> from .tools import ToolRegistry, register_defaults
        >>> ir = IR(); gate = SealGate(); tools = ToolRegistry(gate, root="/tmp")
        >>> register_defaults(tools)
        >>> agent = Agent(ir=ir, gate=gate, tools=tools)
        >>> agent.ingest_knowledge({"inode": "stocke les métadonnées d'un fichier",
        ...                         "métadonnées": "décrivent le fichier"})
        2
        >>> agent._memory_knows_relation("inode", "métadonnées")
        True
        """
        hit_src = self.memory.evoke(src_label, top_k=1)
        hit_tgt = self.memory.evoke(tgt_label, top_k=1)
        if not hit_src or not hit_tgt:
            return False
        from .conscious.graph import cosine, embed

        f_src = embed(hit_src[0].text)
        f_tgt = embed(hit_tgt[0].text)
        return cosine(f_src, f_tgt) >= threshold

    def plane_context(self, max_entities: int = 12) -> str:
        """Compact textual description of the plane for the LLM."""
        lines = []
        for e in self.ir.entities[:max_entities]:
            lines.append(
                f"- {e['id']} ({e['kind']}, {e['ink']}) "
                f"at ({e['bounds']['x']:.0f},{e['bounds']['y']:.0f}) "
                f"text={e.get('text') or ''!r}"
            )
        for r in self.ir.relations[:max_entities]:
            lines.append(f"- relation {r['id']}: {r['source_id']} -> {r['target_id']} ({r['kind']})")
        phase = self.gate.phase
        return f"phase={phase}\n" + ("\n".join(lines) if lines else "(plane is empty)")

    def ingest_knowledge(self, knowledge: dict[str, str], enrich: bool = True) -> int:
        """Learn a set of concepts into the living memory (the vision's books).
        The vision: "comme un enfant à qui on peut apprendre des choses,
        donner des livres, des trucs à ingurgiter." Each concept (label ->
        content) is ingested into the memory graph (Phase 3) with high
        importance, so the agent can later EVOKE it and draw it (Phases
        16-20).

        When the LLM is available and ``enrich`` is True (Phase 21), each
        concept is canonicalized first (MiMo keywords) and the fingerprint
        is built from the canonical form — semantic analogies instead of
        weak lexical ones. Without a key, it degrades gracefully to the raw
        text (the always-available baseline).

        Args:
            knowledge: Mapping of concept label -> its content text.
            enrich: Use LLM canonicalization for the fingerprints when the
                key is present (default True).

        Returns:
            The number of concepts ingested.

        >>> from .ir import IR
        >>> from .seal import SealGate
        >>> from .tools import ToolRegistry, register_defaults
        >>> ir = IR(); gate = SealGate()
        >>> tools = ToolRegistry(gate, root="/tmp"); register_defaults(tools)
        >>> agent = Agent(ir=ir, gate=gate, tools=tools)
        >>> agent.ingest_knowledge({"inode": "stocke les métadonnées"})
        1
        >>> agent.memory.stats()["nodes"]
        1
        """
        for label, content in knowledge.items():
            fingerprint_text = None
            if enrich and self.llm.available:
                canonical = self.llm.canonicalize(f"{label} : {content}")
                if canonical:
                    fingerprint_text = f"{label} : {canonical}"
            self.memory.ingest(
                f"{label} : {content}",
                importance=0.9,
                source="book",
                fingerprint_text=fingerprint_text,
            )
        return len(knowledge)

    def ingest_book(self, book_text: str) -> int:
        """Ingest a RAW text — the child reads a real book (Phase 30).

        The system segments the raw text itself (sentences become knowledge
        fragments), ingests each into the living memory (graph node + field
        seed at a semantic position, P28), and can then EVOKE and DRAW from
        what it read. This is the vision's "donner des livres, des trucs à
        ingurgiter" without ready-made concept pairs.

        Args:
            book_text: The raw book text.

        Returns:
            The number of fragments ingested.

        >>> from .ir import IR
        >>> from .seal import SealGate
        >>> from .tools import ToolRegistry, register_defaults
        >>> ir = IR(); gate = SealGate()
        >>> tools = ToolRegistry(gate, root="/tmp"); register_defaults(tools)
        >>> agent = Agent(ir=ir, gate=gate, tools=tools)
        >>> n = agent.ingest_book("Une première phrase. Une seconde phrase.")
        >>> n
        2
        """
        import re

        fragments = [p.strip() for p in re.split(r"(?<=[.!?])\s+", book_text.strip()) if p.strip()]
        for frag in fragments:
            self.memory.ingest(f"[livre] {frag}", importance=0.7, source="book")
            self._seed_field(frag, canonical=self._canonical(frag))
        return len(fragments)

    # ------------------------------------------------------------- internals
    def _understand(self, text: str) -> dict[str, Any]:
        """LLM intent when available; deterministic intent otherwise."""
        try:
            return self.llm.understand(text, self.plane_context())
        except (LLMUnavailable, Exception):  # noqa: BLE001 — fallback planner
            return self._deterministic_intent(text)

    def _deterministic_intent(self, text: str) -> dict[str, Any]:
        """Rule-based planner: file/shell actions, drawing requests, else speak.

        The deterministic mode keeps O fully functional without an API key:
        keywords drive simple red-ink drawing and tool calls, and the reply is
        assembled from the visible plane state.
        """
        lower = text.lower()
        intent: dict[str, Any] = {"action": "speak", "goal": text, "draw": [], "reply": ""}

        if any(k in lower for k in ("liste", "list", "affiche", "montre", "fichiers", "dossier", "répertoire")):
            intent["action"] = "project"
            intent["goal"] = "list the current directory"
        elif any(k in lower for k in ("explique", "c'est quoi", "qu'est-ce", "dessine", "schéma", "schéma", "comment fonctionne")):
            intent["action"] = "draw"
            intent["goal"] = "draw an explanatory schema"
        elif any(k in lower for k in ("écris", "ecris", "crée", "crée", "fichier", "enregistre", "sauve")):
            intent["action"] = "tool"
            intent["goal"] = "write a file"
        elif any(k in lower for k in ("exécute", "execute", "lance", "commande", "shell", "run")):
            intent["action"] = "tool"
            intent["goal"] = "run a command"
        else:
            intent["action"] = "speak"
        return intent

    def _act(self, intent: dict[str, Any], text: str) -> list[dict[str, Any]]:
        """Execute the intent: draw red entities and/or call tools.

        The drawing order follows the research loop (Phase 20 — the engine's
        "youtube live"): if the request asks to explain a concept the agent
        KNOWS (evocation from the living memory), it draws the evoked
        schematic token by token with a per-token witness audit (Phase 19);
        otherwise it falls back to the seed schema or the tools.
        """
        drew: list[dict[str, Any]] = []
        action = intent.get("action", "speak")

        # The LLM may propose concrete red-ink drawings — materialize them.
        proposed = intent.get("draw") or []
        if proposed:
            drew.extend(self._materialize_drawings(proposed))

        # Evoked drawing from the living memory (Phases 16-19 wired in):
        # the agent explains what it KNOWS, drawn live with per-token audit.
        if action in ("draw", "explain") or any(
            k in text.lower() for k in ("explique", "c'est quoi", "qu'est-ce", "dessine", "schéma", "comment fonctionne")
        ):
            evoked = self._draw_evoked(text)
            drew.extend(evoked)

        if not drew and action in ("draw", "project", "tool") and not self.ir.entities:
            # First schema of the session: an explanatory seed, red ink.
            drew.append(self._draw_seed_schema())

        if action == "tool":
            drew.extend(self._try_tool(intent, text))
        elif action == "project" and self.gate.phase == "live":
            drew.extend(self._project_if_listing(intent, text))

        # The plane is the answer: a filesystem request must PROJECT, even
        # when the LLM chose to answer in words. Results land on the sheet.
        if action != "project" and self._is_listing_request(text) and self.gate.phase == "live":
            drew.extend(self._project_if_listing(intent, text))
        return drew

    def _draw_evoked(self, text: str) -> list[dict[str, Any]]:
        """The engine's "youtube live": evoke a concept from memory and draw it.

        The agent looks into its living memory (the graph of Phase 3 / note
        003), evokes the concept's semantic neighbors (the analogies of
        Phase 16), then draws each as a red-ink box on the IR with an arrow
        from the root — auditing the schematic with the witness AFTER EVERY
        token (per-token self-awareness, Phase 19): a defect introduced by a
        token is repaired immediately, before the next token is placed.

        Args:
            text: The utterance asking for an explanation.

        Returns:
            The red-ink entities drawn (boxes and the root box).

        >>> from .ir import IR
        >>> from .seal import SealGate
        >>> from .tools import ToolRegistry, register_defaults
        >>> ir = IR(); gate = SealGate()
        >>> tools = ToolRegistry(gate, root="/tmp"); register_defaults(tools)
        >>> agent = Agent(ir=ir, gate=gate, tools=tools)
        >>> _ = agent.ingest_knowledge({"inode": "un inode stocke les métadonnées"})
        >>> drew = agent._draw_evoked("explique-moi inode")
        >>> len(drew) >= 1  # the root box is drawn
        True
        """
        if self.memory.stats()["nodes"] == 0:
            return []
        # Evoke the concept + its semantic neighbors (the analogies).
        # When the LLM is available, BOTH sides are canonicalized (Phase 21
        # lesson from P8: canonicalizing only the memory side changes
        # nothing — the query fingerprint must be semantic too, measured
        # +0.38 mean analogy precision).
        query = text
        if self.llm.available:
            canonical = self.llm.canonicalize(text)
            if canonical:
                query = canonical
        hits = self.memory.evoke(query, top_k=3)
        if not hits:
            return []
        root = hits[0]
        # Draw the root box, then each neighbor, auditing per token (P19).
        drew: list[dict[str, Any]] = []
        root_entity = self.ir.add_entity(
            "box", "red", {"x": 80, "y": 160, "w": 200, "h": 70},
            text=root.text[:40],
        )
        drew.append(root_entity)
        self._witness_pass()  # per-token audit: the root is looked at at once
        for i, node in enumerate(hits[1:], start=1):
            neighbor = self.ir.add_entity(
                "box", "red",
                {"x": 80 + i * 260, "y": 160, "w": 200, "h": 70},
                text=node.text[:40],
            )
            drew.append(neighbor)
            self.ir.add_relation(root_entity["id"], neighbor["id"], kind="points_to", ink="red")
            self._witness_pass()  # per-token audit: repaired immediately if bad
        # Semantic self-awareness (Phase 22): after drawing, audit the
        # MEANING of the relations against the living memory; unknown
        # relations are reported (and the narration mentions them).
        unknown = self.semantic_witness()
        if unknown:
            self._last_semantic_issues = unknown
        return drew

    def _project_if_listing(self, intent: dict[str, Any], text: str) -> list[dict[str, Any]]:
        """Project the current directory listing onto the plane (live phase)."""
        drew: list[dict[str, Any]] = []
        result = self.tools.dispatch("fs.list", point=None, path=".")
        if result.get("ok"):
            drew.extend(self._project_fs(result["result"]))
        if result.get("ok") or intent.get("reply") in (None, "", intent.get("goal")):
            intent["reply"] = self._fs_narration(result)
        return drew

    def _is_listing_request(self, text: str) -> bool:
        """Heuristic: does the utterance ask for a directory listing?"""
        lower = text.lower()
        return any(k in lower for k in ("liste", "list", "affiche", "montre", "dossier", "répertoire", "fichiers"))

    def _materialize_drawings(self, drawings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Turn LLM-proposed drawings into real red-ink entities on the plane.

        Each proposal is a dict with kind (box|arrow|label), text, position,
        size and an optional id. Arrows are wired to the entities whose ids
        they reference (falling back to the most recent box when the id is
        unknown). Position offsets keep proposals from stacking.
        """
        drew: list[dict[str, Any]] = []
        id_map: dict[str, str] = {}
        last_box_id: str | None = None
        for i, d in enumerate(drawings[:10]):
            kind = d.get("kind", "box")
            if kind == "arrow":
                source_id = id_map.get(str(d.get("source_id"))) or last_box_id
                target_id = id_map.get(str(d.get("target_id")))
                if source_id is None or target_id is None:
                    continue
                self.ir.add_relation(source_id, target_id, kind="points_to", ink="red")
                continue
            x = 80 + (i % 3) * 320
            y = 180 + (i // 3) * 130
            entity = self.ir.add_entity(
                kind,
                "red",
                {"x": x, "y": y, "w": d.get("w", 220), "h": d.get("h", 70)},
                text=d.get("text") or "",
            )
            drew.append(entity)
            if d.get("id"):
                id_map[str(d["id"])] = entity["id"]
            if kind == "box":
                last_box_id = entity["id"]
        return drew

    def _draw_seed_schema(self) -> dict[str, Any]:
        """A small starter schema (red ink) so the plane is never left empty."""
        e1 = self.ir.add_entity("box", "red", {"x": 200, "y": 160, "w": 180, "h": 60}, text="idée")
        e2 = self.ir.add_entity("box", "red", {"x": 480, "y": 160, "w": 180, "h": 60}, text="structure")
        self.ir.add_relation(e1["id"], e2["id"], kind="explains", ink="red")
        return e1

    def _try_tool(self, intent: dict[str, Any], text: str) -> list[dict[str, Any]]:
        """Write tools only fire inside the circle; read tools always."""
        drew: list[dict[str, Any]] = []
        lower = text.lower()
        if self.gate.phase == "sealed" and any(k in lower for k in ("écris", "ecris", "crée", "crée", "enregistre")):
            result = self.tools.dispatch(
                "fs.write", point={"x": 400, "y": 400},
                path="o-note.txt", content=f"# O note\n{text}\n",
            )
            if result.get("ok"):
                intent["reply"] = f"Fichier écrit : {result['result'].get('path', '?')}"
            else:
                intent["reply"] = (
                    "L'écriture est bloquée : ce point est hors du cercle scellé. "
                    "Trace un cercle autour de la zone où tu veux que j'écrive, puis redemande."
                )
        elif self.gate.phase == "sealed" and any(k in lower for k in ("exécute", "execute", "lance")):
            cmd = text.split("lance", 1)[-1].strip().split("exécute", 1)[-1].strip()
            cmd = cmd or "echo O"
            result = self.tools.dispatch("shell.run", point={"x": 400, "y": 400}, command=cmd)
            if result.get("ok"):
                intent["reply"] = f"Sortie : {result['result'].get('stdout', '')[:200]}"
            else:
                intent["reply"] = (
                    "L'exécution est bloquée : ce point est hors du cercle scellé. "
                    "Le cercle est la porte — trace-le autour de ce que tu veux exécuter."
                )
        elif self.gate.phase == "live" and any(k in lower for k in ("écris", "ecris", "crée", "crée", "enregistre", "exécute", "execute", "lance")):
            intent["reply"] = (
                "Nous sommes en phase live : les outils d'écriture sont fermés. "
                "Trace un cercle autour de ce que tu veux valider, et je pourrai agir."
            )
        return drew

    def _project_fs(self, listing: dict[str, Any]) -> list[dict[str, Any]]:
        """Project a directory listing onto the plane as red entities."""
        drew: list[dict[str, Any]] = []
        x, y = 120, 240
        label = self.ir.add_entity("label", "red", {"x": x, "y": y - 40, "w": 300, "h": 30}, text=listing["path"])
        drew.append(label)
        prev: dict[str, Any] | None = None
        for entry in listing.get("entries", [])[:10]:
            e = self.ir.add_entity(
                "box", "red", {"x": x, "y": y, "w": 220, "h": 42},
                text=f"{'📁' if entry['kind'] == 'dir' else '📄'} {entry['name']}",
                properties={"fs_kind": entry["kind"]},
            )
            drew.append(e)
            if prev is not None:
                self.ir.add_relation(prev["id"], e["id"], kind="part_of", ink="red")
            prev = e
            y += 52
        return drew

    def _fs_narration(self, result: dict[str, Any]) -> str:
        """Voice narration for a filesystem projection."""
        if not result.get("ok"):
            return f"Je n'ai pas pu lire ce dossier : {result.get('error', '?')}"
        entries = result["result"].get("entries", [])
        dirs = sum(1 for e in entries if e["kind"] == "dir")
        return f"J'ai projeté {len(entries)} entrées sur le plan : {dirs} dossiers, {len(entries) - dirs} fichiers."

    def _witness_pass(self) -> dict[str, Any]:
        """The agent looks at its own drawing: audit, repair, report."""
        report = self.witness.inspect(self.ir)
        self.ir.set_orb(state="thinking", intensity=0.6)
        return report.to_dict()

    def _compose_reply(self, intent: dict[str, Any], drew: list[dict[str, Any]]) -> str:
        """The spoken answer: narration of what the agent drew and why.

        When the semantic witness (Phase 22) found unknown relations in the
        drawing, the narration reports them honestly — the agent says what
        it drew that it does not actually know.
        """
        if intent.get("reply"):
            return str(intent["reply"])
        if drew:
            base = f"J'ai dessiné {len(drew)} éléments en rouge sur le plan pour répondre à : {intent.get('goal', '')}."
            if self._last_semantic_issues:
                base += " J'ai tracé des relations que je ne connais pas encore : " + ", ".join(self._last_semantic_issues) + "."
                self._last_semantic_issues = []
            return base
        return "Je t'écoute. Parle, ou dessine sur la feuille."

    def _remember(
        self,
        text: str,
        intent: dict[str, Any] | None = None,
        drew: list[dict[str, Any]] | None = None,
        importance: float | None = None,
        source: str = "utterance",
    ) -> None:
        """Ingest the exchange into Conscious (graph + field).

        Args:
            text: What happened (utterance, seal, stroke).
            intent: The parsed intent dict when available (drives importance).
            drew: Red-ink entities produced (their labels join the memory too).
            importance: Explicit importance override; else derived from intent.
            source: Origin tag stored on the node.
        """
        drew = drew or []
        if importance is None:
            action = (intent or {}).get("action")
            importance = 0.6 if action in ("draw", "tool", "project") else 0.45
        self.memory.ingest(text, importance=importance, source=source)
        for e in drew:
            self.field.stimulus(int(e["bounds"]["x"]) % self.field.size, int(e["bounds"]["y"]) % self.field.size, 0.8)
            self.memory.ingest(
                f"[entity] {e.get('text') or e['id']}", importance=0.5, source="entity"
            )
        self.field.step(alpha=0.15)
        self.field.predict()


def _contains(outer: dict[str, float], inner: dict[str, float]) -> bool:
    """True if ``inner`` bounds lie inside ``outer`` bounds."""
    return (
        outer["x"] <= inner["x"]
        and outer["y"] <= inner["y"]
        and inner["x"] + inner["w"] <= outer["x"] + outer["w"]
        and inner["y"] + inner["h"] <= outer["y"] + outer["h"]
    )
