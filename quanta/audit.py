"""Rescore the entire 256-event slice of the original blind run without a GPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import ROOT, check, read, verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("blind", type=Path)
    args = parser.parse_args()
    eval_rows = verify(args.dataset)
    check(args.blind / "evaluation.jsonl", json.loads((ROOT / "pins.json").read_bytes())["original"])
    rows = read(args.blind / "evaluation.jsonl")
    mask = [r["n"] == 256 for r in rows]
    if eval_rows != [r for r in rows if r["n"] == 256]:
        raise ValueError("The 256-event evaluation must include every eligible group")
    truth = np.array([r["y"] for r in eval_rows])[:, None]
    counts = np.array([r["counts"] for r in eval_rows])
    print("Sign rule, groups correct", int(((counts[:, 1:3].sum(1) > 128) == truth[:, 0]).sum()))
    locks = json.loads((ROOT / "evidence/lock.json").read_bytes())
    report = json.loads((ROOT / "evidence/results.json").read_bytes())
    for arm in ("base", "fixed", "varied"):
        file = args.blind / (arm + ".jsonl")
        check(file, locks[file.name])
        outputs = read(file)
        logits = np.array([o["logits"] for o in outputs])
        pred = logits.argmax(1)
        if not np.array_equal(pred, [int(o["prediction"]) for o in outputs]):
            raise ValueError("Prediction mismatch")
        hits = pred.reshape(len(rows), 24)[mask] == truth
        record = report["metrics"][arm]["256"]
        if hits.mean(0).tolist() != record["by_order"] or hits.all(1).sum() != record["all"]:
            raise ValueError("Recorded metrics differ")
        print(arm, int(hits.sum()), "of", hits.size, "views,", int(hits.all(1).sum()), "of", len(hits), "groups")


if __name__ == "__main__":
    main()
