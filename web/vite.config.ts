import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: `npm run dev` on :5173 proxies the API and frames to `python main.py app` on :8501.
// Build: `npm run build` writes web/dist, which `main.py app` serves (offline, one process).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8501", "/frames": "http://127.0.0.1:8501" },
  },
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 900 },
});
