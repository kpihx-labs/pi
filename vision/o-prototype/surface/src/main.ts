// O — one sheet, zero chrome.
// The surface boots: an infinite living sheet, two inks, a presence.
// Everything else is the engine.

import "./styles.css";
import { Plane } from "./canvas/plane";
import { EngineClient } from "./ws/client";
import { Voice } from "./voice/ports";
import type { ClientMessage, IR, ServerMessage } from "./types";

const canvas = document.getElementById("sheet") as HTMLCanvasElement;
if (!canvas) throw new Error("missing #sheet canvas");

let ir: IR | null = null;
let sealed = false;

const plane = new Plane({
  canvas,
  onStrokeEnd: (points, width) => {
    const id = `st_${Date.now().toString(36)}${Math.floor(Math.random() * 1e4).toString(36)}`;
    send({ type: "stroke.end", stroke_id: id, points, width });
  },
  onSealGesture: (bounds, points) => {
    send({ type: "seal.gesture", bounds, points });
  },
  onUnseal: () => send({ type: "unseal" }),
  onTap: () => plane.setOrb({ state: "listening", attention: 1, intensity: 0.7 }),
  onDwell: () => {
    if (!sealed) plane.setOrb({ state: "listening", attention: 0.6 });
  },
});

function send(msg: ClientMessage): void {
  client.send(msg);
}

const client = new EngineClient(
  `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`,
  handle,
);

function handle(msg: ServerMessage): void {
  switch (msg.type) {
    case "session.start":
      console.log("O session", msg.session_id, msg.phase);
      break;
    case "ir.snapshot":
      ir = msg.ir;
      sealed = msg.ir.session.phase === "sealed";
      plane.applyIR(msg.ir);
      plane.setOrb({ state: msg.ir.motor.orb.state, intensity: msg.ir.motor.orb.intensity });
      break;
    case "phase":
      sealed = msg.value === "sealed";
      plane.setOrb({ state: sealed ? "speaking" : "listening", intensity: sealed ? 0.9 : 0.5 });
      break;
    case "narration":
      plane.showNarration(msg.text);
      if (msg.speak) {
        plane.setOrb({ state: "speaking", intensity: 0.9 });
        voice.speak(msg.text, () => plane.setOrb({ state: "listening", intensity: 0.5 }));
      }
      break;
    case "conscious.tick":
      plane.applyField(msg.field.grid);
      if (ir) ir.motor.orb = { ...ir.motor.orb, ...msg.field && { intensity: 0.5 } };
      break;
    case "consciousness.report":
      console.log("witness:", msg.narrative);
      if (msg.issues.length > 0) {
        plane.showNarration(msg.narrative);
      }
      break;
    case "pong":
    case "error":
      break;
  }
}

// Voice: continuous listening is the default action.
const voice = new Voice({
  onFinal: (text) => {
    if (!text) return;
    plane.setOrb({ state: "thinking", intensity: 0.8, attention: 1 });
    send({ type: "voice.final", text });
  },
  onInterim: () => plane.setOrb({ state: "listening", intensity: 0.7 }),
  onState: (state) => {
    if (state === "listening") plane.setOrb({ state: "listening", intensity: 0.6, attention: 0.7 });
  },
});

// Boot: connect, wake the orb, start listening (user gesture required in
// some browsers — clicking or touching the sheet is the natural act).
client.connect();
plane.setOrb({ state: "dormant", intensity: 0.35 });

const wake = () => {
  plane.setOrb({ state: "listening", intensity: 0.7, attention: 1 });
  if (voice.supported) voice.start();
};
canvas.addEventListener("pointerdown", wake, { once: true });

// Motor layer: 60fps living sheet.
function loop(now: number): void {
  plane.frame(now);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

// Keep the presence breathing even when idle.
setInterval(() => {
  const o = ir?.motor.orb;
  if (o) {
    const pulse = 0.35 + 0.15 * Math.sin(Date.now() / 1400);
    plane.setOrb({ intensity: o.intensity > 0.8 ? o.intensity : Math.max(o.intensity, pulse) });
  }
}, 500);
