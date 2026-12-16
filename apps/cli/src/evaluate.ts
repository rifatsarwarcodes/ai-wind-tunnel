import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { REGION, WindTunnel } from "@tunnel/engine";
import { openGpu } from "@tunnel/gpu/node";
import { TUNNEL } from "@tunnel/solver";
import { type CaseEvidence, quantile } from "@tunnel/trust";
import type { Split } from "./cases.ts";
import { readFlow } from "./flow-file.ts";
import { differenceResidual } from "./residual.ts";

/** Field error against the stored solution. */
interface FieldError {
  /** Root mean square velocity error within `REGION` cells of the body, over inlet speed. */
  near: number;
  /** The same over the whole tunnel. */
  velocity: number;
  /** Root mean square pressure coefficient error near the body. */
  pressure: number;
  /** |drag - true drag| / true drag. */
  drag: number;
  /** 90 % quantile over nearby cells of error / local doubt. */
  local: number;
}

export interface Evaluation {
  id: string;
  family: string;
  reynolds: number;
  steady: boolean;
  predicted: FieldError;
  audits: { steps: number; evidence: Required<CaseEvidence>; error: FieldError }[];
  /** Classical signal for comparison: finite-difference residual of the prediction and the truth. */
  residual: { predicted: number; truth: number };
  /** Steps until the flow settles, starting from rest and from the prediction. */
  steps: { cold: number; warm: number };
  warm: { near: number; drag: number; state: string };
}

const AUDITS = [250, 500, 1000];

/** Runs the shipped pipeline on solved cases and records everything needed for the model card. */
export async function evaluate(
  data: string,
  split: Split,
  modelPath: string,
  out: string,
): Promise<void> {
  const gpu = await openGpu();
  const raw = readFileSync(modelPath);
  const model = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
  const tunnel = await WindTunnel.create(gpu, model);
  mkdirSync(dirname(out), { recursive: true });
  const done = new Set(existsSync(out) ? readEvaluations(out).map((e) => e.id) : []);

  for (const file of readdirSync(join(data, split))
    .filter((f) => f.endsWith(".flow"))
    .sort()) {
    const { header, sdf, field } = readFlow(join(data, split, file));
    if (done.has(header.id)) continue;
    const truth = header.coefficients[0];
    const compare = async (drag: number): Promise<FieldError> => ({
      ...fieldError(await gpu.readF32(tunnel.flow), field, sdf, await gpu.readF32(tunnel.doubt)),
      drag: Math.abs(drag - truth) / truth,
    });
    tunnel.setField(sdf, header.length, header.reynolds, header.area);
    const prediction = await tunnel.predict("careful");
    const predicted = await compare(prediction.coefficients[0]);
    const cellViscosity = header.length / header.reynolds;
    const residual = {
      predicted: differenceResidual(await gpu.readF32(tunnel.flow), sdf, cellViscosity),
      truth: differenceResidual(field, sdf, cellViscosity),
    };
    const audits: Evaluation["audits"] = [];
    for (const steps of AUDITS) {
      const audit = await tunnel.audit(steps);
      audits.push({
        steps,
        evidence: audit.evidence as Required<CaseEvidence>,
        error: await compare(audit.coefficients[0]),
      });
    }
    // Predicting again drops the audited run, so warm starts are timed from the prediction itself.
    await tunnel.predict("careful");
    let last = { steps: 0, state: "", drag: 0 };
    for await (const p of tunnel.verify()) {
      last = { steps: p.steps, state: p.state, drag: p.coefficients[0] };
    }
    const warm = await compare(last.drag);
    const result: Evaluation = {
      id: header.id,
      family: header.family,
      reynolds: header.reynolds,
      steady: header.steady,
      predicted,
      audits,
      residual,
      steps: { cold: header.steps, warm: last.steps },
      warm: { near: warm.near, drag: warm.drag, state: last.state },
    };
    appendFileSync(out, `${JSON.stringify(result)}\n`);
    const percent = (v: number): string => `${(100 * v).toFixed(1)}%`.padStart(6);
    console.log(
      `${header.id} ${header.family.padEnd(9)} error ${percent(predicted.near)} ->${percent(audits[1].error.near)}` +
        `  drag ${percent(predicted.drag)} ->${percent(audits[1].error.drag)}` +
        `  steps ${header.steps} -> ${last.steps}`,
    );
  }
  gpu.destroy();
}

export const readEvaluations = (path: string): Evaluation[] =>
  readFileSync(path, "utf8")
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line));

function fieldError(
  flow: Float32Array,
  truth: Float32Array,
  sdf: Float32Array,
  doubt: Float32Array,
): Omit<FieldError, "drag"> {
  const ratios = new Float32Array(TUNNEL.nx * TUNNEL.ny * TUNNEL.nz);
  let [near, all, pressure, nearCount, allCount] = [0, 0, 0, 0, 0];
  for (let i = 0; i < sdf.length; i++) {
    if (sdf[i] <= 0) continue;
    const k = i * 4;
    const e2 =
      (flow[k] - truth[k]) ** 2 +
      (flow[k + 1] - truth[k + 1]) ** 2 +
      (flow[k + 2] - truth[k + 2]) ** 2;
    all += e2;
    allCount += 1;
    if (sdf[i] >= REGION) continue;
    ratios[nearCount] = Math.sqrt(e2) / doubt[i];
    near += e2;
    pressure += (flow[k + 3] - truth[k + 3]) ** 2;
    nearCount += 1;
  }
  return {
    near: Math.sqrt(near / nearCount),
    velocity: Math.sqrt(all / allCount),
    pressure: Math.sqrt(pressure / nearCount),
    local: quantile(ratios.subarray(0, nearCount), 0.9),
  };
}
