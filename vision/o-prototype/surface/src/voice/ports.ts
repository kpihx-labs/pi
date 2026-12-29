// Voice ports — the voice is the default action.
//
// Listening: continuous Web Speech API recognition (no button, no wake word —
// you speak, the system hears you). Speaking: speech synthesis with a natural
// rhythm. Text is secondary: subtitles appear while the agent speaks and fade.

// Minimal Web Speech API surface (not in the DOM lib).
interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((e: SpeechRecognitionEventLike) => void) | null;
  onend: (() => void) | null;
  onerror: ((e: unknown) => void) | null;
  start(): void;
  stop(): void;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<{ isFinal: boolean; [i: number]: { transcript: string } }>;
}

export interface VoicePorts {
  listening?: boolean; // internal state mirror, not set by the caller
  onFinal: (text: string) => void;
  onInterim: (text: string) => void;
  onState: (state: "idle" | "listening") => void;
}

function pickVoice(): SpeechSynthesisVoice | null {
  const voices = window.speechSynthesis.getVoices();
  const fr = voices.find((v) => v.lang === "fr-FR") ?? voices.find((v) => v.lang.startsWith("fr"));
  return fr ?? voices[0] ?? null;
}

export class Voice {
  private recognition: SpeechRecognitionLike | null = null;
  private listening = false;
  private restartTimer: number | null = null;

  constructor(private ports: VoicePorts) {
    type Ctor = new () => SpeechRecognitionLike;
    const SR: Ctor | undefined =
      (window as unknown as { SpeechRecognition?: Ctor }).SpeechRecognition ??
      (window as unknown as { webkitSpeechRecognition?: Ctor }).webkitSpeechRecognition;
    if (SR) {
      this.recognition = new SR();
      const rec = this.recognition;
      rec.lang = "fr-FR";
      rec.continuous = true;
      rec.interimResults = true;
      rec.onresult = (e) => {
        let interim = "";
        for (let i = e.resultIndex; i < e.results.length; i++) {
          const r = e.results[i];
          if (r.isFinal) this.ports.onFinal(r[0].transcript.trim());
          else interim += r[0].transcript;
        }
        if (interim) this.ports.onInterim(interim);
      };
      rec.onend = () => {
        // Keep listening in continuous mode (reconnect after silence).
        this.listening = false;
        this.ports.onState("idle");
        if (this.restartTimer !== null) {
          this.restartTimer = window.setTimeout(() => {
            this.start();
          }, 300);
        }
      };
      rec.onerror = () => {
        this.listening = false;
        this.ports.onState("idle");
      };
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.onvoiceschanged = () => pickVoice();
    }
  }

  get supported(): boolean {
    return this.recognition !== null;
  }

  start(): void {
    const rec = this.recognition;
    if (!rec || this.listening) return;
    try {
      rec.start();
      this.listening = true;
      this.ports.onState("listening");
    } catch {
      /* already started */
    }
  }

  stop(): void {
    this.listening = false;
    this.ports.onState("idle");
    if (this.restartTimer !== null) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    this.recognition?.stop();
  }

  /** Speak a narration. Returns the speech utterance (for callbacks). */
  speak(text: string, onEnd?: () => void): void {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "fr-FR";
    u.rate = 1.0;
    u.pitch = 1.0;
    const v = pickVoice();
    if (v) u.voice = v;
    if (onEnd) u.onend = onEnd;
    window.speechSynthesis.speak(u);
  }

  cancel(): void {
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }
}
