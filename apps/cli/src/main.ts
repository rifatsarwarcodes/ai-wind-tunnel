import { parseArgs } from "node:util";
import { SPLITS, type Split } from "./cases.ts";
import { generate } from "./dataset.ts";

const USAGE = `Usage: pnpm tunnel <command> [options]

  dataset   Solve cases for one or more splits (train, calibration, test, unfamiliar)
            --split calibration,train  --count 160,1200  --out data
`;

const [command, ...rest] = process.argv.slice(2);
const { values } = parseArgs({
  args: rest,
  options: {
    split: { type: "string", default: "train" },
    count: { type: "string", default: "8" },
    out: { type: "string", default: "data" },
  },
});

switch (command) {
  case "dataset": {
    const counts = values.count.split(",").map(Number);
    const splits = values.split.split(",").map((name, i) => {
      if (!SPLITS.includes(name as Split)) throw new Error(`Unknown split ${name}`);
      return { split: name as Split, count: counts[i] ?? counts[0] };
    });
    await generate(values.out, splits);
    break;
  }
  default:
    console.log(USAGE);
    process.exitCode = command ? 1 : 0;
}
