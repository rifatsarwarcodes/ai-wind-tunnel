import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Relative URLs let the build run from any folder of any static host.
  base: "./",
  build: { target: "es2024" },
  worker: { format: "es" },
});
