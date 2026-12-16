import { defineConfig } from "vitest/config";

// CI has no GPU. A software driver runs the same shaders correctly but tens of times slower.
const patience = process.env.CI ? 400_000 : 120_000;

export default defineConfig({
  test: {
    include: ["packages/*/test/**/*.test.ts", "apps/*/test/**/*.test.ts"],
    // Simulations share one GPU; running files in parallel only makes each of them slower.
    fileParallelism: false,
    testTimeout: patience,
    hookTimeout: patience,
  },
});
