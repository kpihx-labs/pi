import { defineConfig } from "vite";

// O surface — the infinite sheet. Dev server proxies the engine websocket.
export default defineConfig({
  server: {
    port: 5180,
    host: "127.0.0.1",
    proxy: {
      "/ws": { target: "ws://127.0.0.1:8100", ws: true },
      "/health": { target: "http://127.0.0.1:8100" },
      "/config": { target: "http://127.0.0.1:8100" },
    },
  },
  build: { outDir: "dist", target: "es2022" },
});
