"""
Print one table comparing your GAT run with the GraphAny baseline.

    python scripts/compare.py --config config.yaml --graphany-dir results/graphany

GAT side:      newest <out_dir>/<run>/train.log; reads its final "Done." line.
GraphAny side: newest results/graphany/<timestamp>/; reads meta.json and run.log.

Also writes results/comparison.json.

Units: your script logs accuracy as a fraction (0.9388). GraphAny's README example logs
percentages (test_acc: 73.9), so its value is divided by 100 here. If your GraphAny
version logs fractions, change GRAPHANY_PCT_TO_FRAC to 1.0.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import yaml

GRAPHANY_PCT_TO_FRAC = 0.01

# Final line written by train_gat_reddit2.py.
TRAIN_DONE = re.compile(
    r"Done\. Best val ([\d.]+) \(chance ([\d.]+)\) at epoch (\d+) \(test ([\d.]+)\)"
)
NUMBER = r"(nan|-?\d+(?:\.\d+)?)"


def load_gat(config_path: str, run_override):
    out_dir = Path(yaml.safe_load(open(config_path))["out_dir"])
    if run_override:
        run = Path(run_override)
    else:
        runs = [p for p in out_dir.glob("*") if (p / "train.log").is_file()]
        if not runs:
            sys.exit(f"No training runs with a train.log under {out_dir}")
        run = max(runs, key=lambda p: (p / "train.log").stat().st_mtime)

    done = TRAIN_DONE.findall((run / "train.log").read_text())
    if not done:
        sys.exit(f"{run / 'train.log'} has no 'Done.' line; did the run finish?")
    val, chance, epoch, test = done[-1]
    return {
        "run": str(run),
        "best_val_acc": float(val),
        "test_acc": float(test),
        "best_epoch": int(epoch),
        "chance_acc": float(chance),
    }


def load_graphany(graphany_dir: str):
    runs = sorted(p for p in Path(graphany_dir).glob("*") if (p / "meta.json").is_file())
    if not runs:
        sys.exit(f"No GraphAny runs with a meta.json under {graphany_dir}")
    run = runs[-1]
    meta = json.loads((run / "meta.json").read_text())
    if meta["exit_code"] != 0:
        sys.exit(f"Latest GraphAny run failed (exit {meta['exit_code']}): {run / 'run.log'}")

    text = (run / "run.log").read_text()
    key = meta["result_key"]
    # Not preceded by a word char, '/', '.' or '-', so `test_acc` never matches
    # `ind/cora_test_acc`. The last match wins (the final results block).
    pattern = rf"(?<![\w/.\-]){re.escape(key)}\s*[:=]\s*{NUMBER}"
    found = re.findall(pattern, text)
    if not found:
        keys = sorted(set(re.findall(rf"([\w/.\-]*_acc)\s*[:=]\s*{NUMBER}", text)))
        sys.exit(
            f"Key '{key}' not found in {run / 'run.log'}.\n"
            f"Accuracy-like keys that were logged: {[k for k, _ in keys]}\n"
            "Set GRAPHANY_RESULT_KEY in graphany.env to one of these."
        )
    raw = float(found[-1])
    return {
        "run": str(run),
        "graphany_commit": meta["graphany_commit"],
        "graphany_uncommitted_files": meta["graphany_uncommitted_files"],
        "dataset": meta["dataset"],
        "result_key": key,
        "test_acc_raw": raw,
        "test_acc": raw * GRAPHANY_PCT_TO_FRAC,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="the YAML config used for training")
    ap.add_argument("--graphany-dir", required=True, help="folder holding GraphAny run folders")
    ap.add_argument("--train-run", help="specific training run dir (default: newest)")
    ap.add_argument("--out", default="results/comparison.json")
    args = ap.parse_args()

    gat = load_gat(args.config, args.train_run)
    ga = load_graphany(args.graphany_dir)

    print(f"{'model':<10} {'best val':>9} {'test':>8}   source")
    print(f"{'GAT':<10} {gat['best_val_acc']:>9.4f} {gat['test_acc']:>8.4f}   {gat['run']}")
    print(
        f"{'GraphAny':<10} {'-':>9} {ga['test_acc']:>8.4f}   "
        f"{ga['run']} @ {ga['graphany_commit'][:10]} ({ga['result_key']}={ga['test_acc_raw']})"
    )
    if ga["graphany_uncommitted_files"]:
        print(
            f"\nWARNING: the GraphAny submodule had {ga['graphany_uncommitted_files']} "
            "uncommitted file(s) for this run, so the commit above does not fully describe it."
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"gat": gat, "graphany": ga}, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
