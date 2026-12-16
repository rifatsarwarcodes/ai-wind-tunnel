import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { SPLITS, type Split } from "./cases.ts";
import { generate } from "./dataset.ts";
import { evaluate } from "./evaluate.ts";
import { trustFigure } from "./figure.ts";
import { report, writeCalibration } from "./report.ts";
import { validate } from "./validate.ts";

const CALIBRATION = "apps/studio/public/model/calibration.json";

const USAGE = `Usage: pnpm tunnel <command> [options]

  dataset   Solve cases for one or more splits (train, calibration, test, unfamiliar)
            --split calibration,train  --count 160,1200  --out data
  evaluate  Run the full pipeline on solved cases and record its errors
            --split test  --data data  --model FILE  --out FILE.jsonl
  calibrate Learn error margins from evaluation/calibration.jsonl for the studio
  report    Print the accuracy report from evaluation/{test,unfamiliar,baseline}.jsonl
  figure    Draw the trust signals against true errors  --out docs/images/trust.svg
  validate  Compare sphere drag with the standard correlation
            --reynolds 20,50,100,200  --out evaluation/validation.json
`;

const [command, ...rest] = process.argv.slice(2);
const { values } = parseArgs({
  args: rest,
  options: {
    split: { type: "string", default: "train" },
    count: { type: "string", default: "8" },
    data: { type: "string", default: "data" },
    model: { type: "string", default: "apps/studio/public/model/surrogate.safetensors" },
    reynolds: { type: "string", default: "20,50,100,200" },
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
  case "calibrate": {
    const c = writeCalibration("evaluation/calibration.jsonl", values.out ?? CALIBRATION);
    console.log(JSON.stringify(c, null, 2));
    break;
  }
  case "report": {
    const baseline = "evaluation/baseline.jsonl";
    console.log(
      report(
        [
          { name: "familiar shapes", path: "evaluation/test.jsonl" },
          { name: "unfamiliar shapes", path: "evaluation/unfamiliar.jsonl" },
        ],
        existsSync(baseline) ? baseline : undefined,
        JSON.parse(readFileSync(CALIBRATION, "utf8")),
      ),
    );
    break;
  }
  case "figure": {
    const svg = trustFigure("evaluation/test.jsonl", "evaluation/unfamiliar.jsonl");
    writeFileSync(values.out ?? "docs/images/trust.svg", svg);
    break;
  }
  case "validate": {
    await validate(
      values.reynolds.split(",").map(Number),
      values.out ?? "evaluation/validation.json",
    );
    break;
  }
  default:
    console.log(USAGE);
    process.exitCode = command ? 1 : 0;
}
