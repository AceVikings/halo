"""Pre-registered checkpoint selection on dev only (never test).

GRPO replaces SFT if, on dev, the escalation rate needed to reach 95% of the reference model's accuracy falls
with a paired bootstrap 95% CI excluding 0, and local accuracy drops by at most 1 point.
usage: python select_checkpoint.py --sft dev_sk_scored.jsonl --grpo dev_grpo_scored.jsonl [--base dev_base_scored.jsonl]
"""

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval import _calibration, _selective, _system  # noqa: E402

BOOTSTRAP = 2000
MAX_LOCAL_DROP = 0.01


def _load(path: Path) -> dict[str, tuple[bool, float]]:
    out = {}
    for line in path.open():
        r = json.loads(line)
        p = r["parsed"][0]
        out[r["id"]] = (bool(r["correct"][0]), float(p["confidence"]) if p else 1.0)  # invalid = confident wrong
    return out


def _metrics(ids, rows, frontier):
    correct = [rows[i][0] for i in ids]
    conf = [rows[i][1] for i in ids]
    sysm = _system(conf, correct, [frontier[i] for i in ids])
    return {"local_acc": sum(correct) / len(ids), **_selective(conf, correct), **_calibration(conf, correct),
            "escalations_to_95": sysm["escalations_to_95pct_frontier"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", type=Path, required=True)
    ap.add_argument("--grpo", type=Path, required=True)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--frontier", type=Path, default=HERE / "data" / "frontier_qwen3_32b.jsonl")
    args = ap.parse_args()
    frontier = {json.loads(l)["id"]: bool(json.loads(l)["correct"][0]) for l in args.frontier.open()}
    runs = {"sft": _load(args.sft), "grpo": _load(args.grpo)}
    if args.base:
        runs["base"] = _load(args.base)
    ids = sorted(set.intersection(*(set(r) for r in runs.values())) & set(frontier))
    report = {name: _metrics(ids, rows, frontier) for name, rows in runs.items()}
    rng = random.Random(0)
    deltas = []
    for _ in range(BOOTSTRAP):
        sample = [rng.choice(ids) for _ in ids]
        deltas.append(_metrics(sample, runs["grpo"], frontier)["escalations_to_95"]
                      - _metrics(sample, runs["sft"], frontier)["escalations_to_95"])
    deltas.sort()
    ci = (deltas[int(0.025 * BOOTSTRAP)], deltas[int(0.975 * BOOTSTRAP)])
    local_drop = report["sft"]["local_acc"] - report["grpo"]["local_acc"]
    choose_grpo = ci[1] < 0 and local_drop <= MAX_LOCAL_DROP
    report["decision"] = {"n_dev": len(ids), "delta_escalations_ci95": ci, "local_acc_drop": local_drop,
                          "selected": "grpo" if choose_grpo else "sft"}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
