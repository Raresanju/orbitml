import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Node's process.env, typed locally so the config needs no @types/node.
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Point at another API port with ORBITML_API=http://127.0.0.1:8001 npm run dev
    proxy: { '/api': env.ORBITML_API ?? 'http://127.0.0.1:8000' },
  },
  // The SGP4 worker imports satellite.js, whose optional WASM build uses top-level await.
  worker: { format: 'es' },
  build: {
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks: (id: string) =>
          id.includes('node_modules/three') || id.includes('@react-three') ? 'three' : undefined,
      },
    },
  },
});
