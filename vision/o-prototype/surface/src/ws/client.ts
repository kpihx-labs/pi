// WebSocket client for the O engine — the wire to the shared plane.

import type { ClientMessage, ServerMessage } from "../types";

export type OnMessage = (msg: ServerMessage) => void;

export class EngineClient {
  private ws: WebSocket | null = null;
  private retries = 0;
  private queue: ClientMessage[] = [];

  constructor(private url: string, private onMessage: OnMessage) {}

  connect(): void {
    try {
      this.ws = new WebSocket(this.url);
    } catch {
      setTimeout(() => this.connect(), 1000);
      return;
    }
    this.ws.onmessage = (e) => {
      try {
        this.onMessage(JSON.parse(e.data) as ServerMessage);
      } catch {
        /* ignore malformed frames */
      }
    };
    this.ws.onopen = () => {
      this.retries = 0;
      for (const m of this.queue) this.ws?.send(JSON.stringify(m));
      this.queue = [];
    };
    this.ws.onclose = () => {
      this.retries += 1;
      setTimeout(() => this.connect(), Math.min(5000, 500 * 2 ** this.retries));
    };
  }

  send(msg: ClientMessage): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(msg));
    } else {
      this.queue.push(msg);
    }
  }
}
