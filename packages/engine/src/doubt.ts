import type { Gpu, Kernel } from "@tunnel/gpu";
import type { Grid } from "@tunnel/solver";
import type { CaseEvidence } from "@tunnel/trust";

/** Errors and evidence are measured within this many cells of the body, where the flow matters. */
export const REGION = 16;

/** Field signals of a case; the drag signal comes from the network directly. */
export type FieldEvidence = Omit<CaseEvidence, "dragDoubt">;

/**
 * Local doubt per cell. Before an audit it is the network's expected error plus the disagreement
 * between symmetric views. Afterwards it is mostly how fast the solver is still moving the cell,
 * with a share of the total movement and of the earlier doubt, so that places the audit has not
 * reached yet are not declared safe.
 */
const shader = (g: Grid): string => /* wgsl */ `
struct Params { audited: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> sdf: array<f32>;
@group(0) @binding(2) var<storage, read> claims: array<vec4<f32>>;  // expected u, cp; spread u, cp
@group(0) @binding(3) var<storage, read> predicted: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> earlier: array<vec4<f32>>;    // a quarter before the end
@group(0) @binding(5) var<storage, read> solved: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> doubt: array<f32>;
@group(0) @binding(7) var<storage, read_write> rows: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x + ${g.ny}u * gid.y;
  var sum = vec4<f32>(0.0);
  var count = 0.0;
  for (var x = 0u; x < ${g.nx}u; x++) {
    let id = x + ${g.nx}u * row;
    if (sdf[id] <= 0.0) { doubt[id] = 0.0; continue; }
    let claim = claims[id].xz;
    var local = claim.x + claim.y;
    var moved = vec2<f32>(0.0);
    if (P.audited != 0u) {
      moved = vec2<f32>(distance(predicted[id].xyz, solved[id].xyz),
                        distance(earlier[id].xyz, solved[id].xyz));
      local = moved.y + 0.1 * moved.x + 0.05 * local;
    }
    doubt[id] = local + 0.001;
    if (sdf[id] < ${REGION}.0) {
      sum += vec4<f32>(claim * claim, moved * moved);
      count += 1.0;
    }
  }
  rows[row * 2u] = sum;
  rows[row * 2u + 1u] = vec4<f32>(count, 0.0, 0.0, 0.0);
}`;

interface Inputs {
  sdf: GPUBuffer;
  claims: GPUBuffer;
  predicted: GPUBuffer;
  earlier: GPUBuffer;
  solved: GPUBuffer;
}

export class DoubtMap {
  /** Uncalibrated local doubt, relative to inlet speed. */
  readonly field: GPUBuffer;
  private readonly gpu: Gpu;
  private readonly grid: Grid;
  private readonly kernel: Kernel;
  private readonly params: GPUBuffer;
  private readonly rows: GPUBuffer;
  private readonly bind: GPUBindGroup;

  static async create(gpu: Gpu, grid: Grid, inputs: Inputs): Promise<DoubtMap> {
    return new DoubtMap(gpu, grid, await gpu.kernel("trust.doubt", shader(grid)), inputs);
  }

  private constructor(gpu: Gpu, grid: Grid, kernel: Kernel, inputs: Inputs) {
    this.gpu = gpu;
    this.grid = grid;
    this.kernel = kernel;
    this.params = gpu.uniform("doubt.params", 16);
    this.field = gpu.storage("doubt.field", grid.nx * grid.ny * grid.nz * 4);
    this.rows = gpu.storage("doubt.rows", grid.ny * grid.nz * 32);
    const { sdf, claims, predicted, earlier, solved } = inputs;
    this.bind = kernel.bind(
      this.params,
      sdf,
      claims,
      predicted,
      earlier,
      solved,
      this.field,
      this.rows,
    );
  }

  /** Updates `field` and returns the case-level signals. */
  async measure(audited: boolean): Promise<FieldEvidence> {
    this.gpu.write(this.params, Uint32Array.of(audited ? 1 : 0, 0, 0, 0));
    this.gpu.submit((e) => {
      const pass = e.beginComputePass();
      pass.setPipeline(this.kernel.pipeline);
      pass.setBindGroup(0, this.bind);
      pass.dispatchWorkgroups(this.grid.ny / 8, this.grid.nz / 8);
      pass.end();
    });
    const rows = await this.gpu.readF32(this.rows);
    const sums = new Float64Array(8);
    for (let i = 0; i < rows.length; i++) sums[i % 8] += rows[i];
    const [expected, disagreement, drift, pace] = sums.map((s) => Math.sqrt(s / sums[4]));
    return audited ? { expected, disagreement, drift, pace } : { expected, disagreement };
  }

  destroy(): void {
    for (const b of [this.params, this.field, this.rows]) b.destroy();
  }
}
