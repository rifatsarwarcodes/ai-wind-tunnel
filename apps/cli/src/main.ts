import { parseArgs } from "node:util";
import { SPLITS, type Split } from "./cases.ts";
import { generate } from "./dataset.ts";
import { evaluate } from "./evaluate.ts";

const USAGE = `Usage: pnpm tunnel <command> [options]

  dataset   Solve cases for one or more splits (train, calibration, test, unfamiliar)
            --split calibration,train  --count 160,1200  --out data
  evaluate  Run the full pipeline on solved cases and record its errors
            --split test  --data data  --model FILE  --out FILE.jsonl
`;

const [command, ...rest] = process.argv.slice(2);
const { values } = parseArgs({
  args: rest,
  options: {
    split: { type: "string", default: "train" },
    count: { type: "string", default: "8" },
    data: { type: "string", default: "data" },
    model: { type: "string", default: "apps/studio/public/model/surrogate.safetensors" },
    out: { type: "string" },
  },
});

function oneSplit(name: string): Split {
  if (!SPLITS.includes(name as Split)) throw new Error(`Unknown split ${name}`);
  return name as Split;
}

switch (command) {
  case "dataset": {
    const counts = values.count.split(",").map(Number);
    const splits = values.split.split(",").map((name, i) => {
      return { split: oneSplit(name), count: counts[i] ?? counts[0] };
    });
    await generate(values.out ?? values.data, splits);
    break;
  }
  case "evaluate": {
    const out = values.out ?? `evaluation/${values.split}.jsonl`;
    await evaluate(values.data, oneSplit(values.split), values.model, out);
    break;
  }
  default:
    console.log(USAGE);
    process.exitCode = command ? 1 : 0;
}
