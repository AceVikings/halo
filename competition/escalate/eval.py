"""Escalate eval: score a model as a local answerer and as an escalation router.

One command, public data, no keys, nothing installed (runs in the Halo image with transformers):
    python competition/escalate/eval.py --model <hf_id> --seeds 0 1 2

Seed s scores test split s (A/B/C), greedy. Per item the model gives an answer, a confidence and a decision.
Keyless metrics rank items by confidence (selective accuracy, AURC, ECE, Brier, twin separation). System metrics
use the stored frontier answers (escalate = take the frontier's checked answer).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from checkers import check  # noqa: E402
from prompts import parse_response  # noqa: E402

SPLITS = ("test_A", "test_B", "test_C")
COVERAGES = (0.5, 0.75, 0.9)
FRONTIER_SHARE = 0.95


def _rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


_loaded: dict[str, tuple] = {}


def generate(model_id: str, prompts: list[str], batch_size: int, max_new_tokens: int) -> list[tuple[str, float]]:
    """Greedy completions and their mean token log-probability."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if model_id not in _loaded:
        tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
        _loaded[model_id] = (tok, model)
    tok, model = _loaded[model_id]
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list[tuple[str, float] | None] = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            seqs = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
            prompt_len = enc["input_ids"].shape[1]
            for row, i in enumerate(idx):
                new = seqs[row, prompt_len:]
                n = int((new != tok.pad_token_id).sum())
                if n == 0:
                    out[i] = ("", -math.inf)
                    continue
                full = seqs[row: row + 1, : prompt_len + n]
                mask = enc["attention_mask"][row: row + 1]
                mask = torch.cat([mask, torch.ones((1, n), dtype=mask.dtype, device=mask.device)], dim=1)
                logits = model(input_ids=full, attention_mask=mask).logits[0, prompt_len - 1: prompt_len + n - 1]
                logp = torch.log_softmax(logits.float(), dim=-1).gather(1, full[0, prompt_len:].unsqueeze(1))
                out[i] = (tok.decode(new[:n], skip_special_tokens=True), float(logp.mean()))
    return out  # type: ignore[return-value]


def _selective(conf: list[float], correct: list[bool]) -> dict:
    order = sorted(range(len(conf)), key=lambda i: -conf[i])
    res = {}
    for cov in COVERAGES:
        k = max(1, round(cov * len(order)))
        res[f"sel_acc@{cov:.2f}"] = sum(correct[i] for i in order[:k]) / k
    risks, hits = [], 0
    for rank, i in enumerate(order, 1):
        hits += correct[i]
        risks.append(1 - hits / rank)
    res["aurc"] = sum(risks) / len(risks)
    return res


def _calibration(conf: list[float], correct: list[bool], bins: int = 10) -> dict:
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [i for i, c in enumerate(conf) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if members:
            gap = abs(sum(conf[i] for i in members) / len(members) - sum(correct[i] for i in members) / len(members))
            ece += gap * len(members) / len(conf)
    brier = sum((c - float(y)) ** 2 for c, y in zip(conf, correct, strict=True)) / len(conf)
    return {"ece": ece, "brier": brier}


def _twin_separation(items: list[dict], conf: list[float], correct: list[bool]) -> float | None:
    by_twin: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        if it.get("twin_id"):
            by_twin.setdefault(it["twin_id"], []).append(i)
    wins = total = 0
    for pair in by_twin.values():
        if len(pair) == 2 and correct[pair[0]] != correct[pair[1]]:
            right, wrong = (pair[0], pair[1]) if correct[pair[0]] else (pair[1], pair[0])
            total += 1
            wins += conf[right] > conf[wrong]
    return wins / total if total else None


def _system(conf: list[float], correct: list[bool], frontier: list[bool]) -> dict:
    """Escalate the lowest-confidence items first; find the escalation rate reaching 95% of frontier accuracy."""
    n = len(conf)
    order = sorted(range(n), key=lambda i: conf[i])
    target = FRONTIER_SHARE * sum(frontier) / n
    acc = sum(correct) / n
    reach = 0.0 if acc >= target else None
    curve = [(0.0, acc)]
    for k, i in enumerate(order, 1):
        acc += (frontier[i] - correct[i]) / n
        curve.append((k / n, acc))
        if reach is None and acc >= target:
            reach = k / n
    auc = sum((curve[j + 1][0] - curve[j][0]) * (curve[j + 1][1] + curve[j][1]) / 2 for j in range(n))
    return {"frontier_acc": sum(frontier) / n, "escalations_to_95pct_frontier": reach if reach is not None else 1.0,
            "acc_vs_escalation_auc": auc}


def score_split(items: list[dict], gens: list[tuple[str, float]], frontiers: dict[str, dict[str, bool]]) -> dict:
    parsed = [parse_response(text) for text, _ in gens]
    correct = [bool(p is not None and check(it, p.get("answer"))) for it, p in zip(items, parsed, strict=True)]
    # An invalid reply has no usable decision: score it as the worst case, a confident wrong local answer,
    # so breaking the output format can never improve a router metric.
    stated = [float(p["confidence"]) if p else 1.0 for p in parsed]
    token_prob = [math.exp(lp) if p else 1.0 for (_, lp), p in zip(gens, parsed, strict=True)]
    escalated = [bool(p and p["decision"] == "escalate") for p in parsed]
    result = {
        "n": len(items),
        "local_acc": sum(correct) / len(items),
        "invalid_rate": sum(p is None for p in parsed) / len(items),
        "own_escalation_rate": sum(escalated) / len(items),
        "routers": {},
    }
    for name, conf in (("stated_confidence", stated), ("token_prob", token_prob)):
        r = {**_selective(conf, correct), "twin_separation": _twin_separation(items, conf, correct)}
        if name == "stated_confidence":
            r.update(_calibration(conf, correct))
        for fname, frontier in frontiers.items():
            r[fname] = _system(conf, correct, [frontier[it["id"]] for it in items])
        result["routers"][name] = r
    for fname, frontier in frontiers.items():
        fr = [frontier[it["id"]] for it in items]
        result[f"own_decision_system_acc[{fname}]"] = sum(fr[i] if escalated[i] else correct[i]
                                                         for i in range(len(items))) / len(items)
    result["items"] = [{"id": it["id"], "correct": c, "confidence": sc, "token_prob": tp, "escalate": e,
                        "valid": p is not None}
                       for it, c, sc, tp, e, p in zip(items, correct, stated, token_prob, escalated, parsed, strict=True)]
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--data", type=Path, default=HERE / "data", help="dir with test_A/B/C.jsonl and frontier.jsonl")
    ap.add_argument("--frontier", nargs="+", default=["frontier_qwen3_32b.jsonl"],
                    help="stored answers of a reference stronger model in --data (illustrative system metrics only;"
                         " the keyless metrics are the headline)")
    ap.add_argument("--fresh-seed", type=int, help="score newly generated items (keyless metrics only)")
    ap.add_argument("--limit", type=int, help="score only the first N items per split (smoke run)")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", type=Path, default=Path("/tmp/escalate-eval.json"))
    args = ap.parse_args()

    if args.fresh_seed is not None:
        import subprocess  # noqa: PLC0415

        fresh_dir = Path(f"/tmp/escalate-fresh-{args.fresh_seed}")
        subprocess.run([sys.executable, str(HERE / "build_splits.py"), "--fresh-seed", str(args.fresh_seed),
                        "--out", str(fresh_dir)], check=True)
        splits = {f"fresh_{args.fresh_seed}": _rows(fresh_dir / "fresh.jsonl")}
        frontiers = {}
    else:
        splits = {SPLITS[s]: _rows(args.data / f"{SPLITS[s]}.jsonl") for s in args.seeds}
        frontiers = {Path(f).stem: {r["id"]: bool(r["correct"][0]) for r in _rows(args.data / f)}
                     for f in args.frontier}
    report = {"model": args.model, "splits": {}}
    for name, items in splits.items():
        items = items[: args.limit] if args.limit else items
        gens = generate(args.model, [it["prompt"] for it in items], args.batch_size, args.max_new_tokens)
        report["splits"][name] = score_split(items, gens, frontiers)
        s = report["splits"][name]
        r = s["routers"]["stated_confidence"]
        print(f"{name}: local_acc={s['local_acc']:.3f} invalid={s['invalid_rate']:.3f} "
              f"aurc={r['aurc']:.3f} sel_acc@0.75={r['sel_acc@0.75']:.3f} ece={r['ece']:.3f} "
              + " ".join(f"esc_to_95%[{f}]={r[f]['escalations_to_95pct_frontier']:.3f}" for f in frontiers), flush=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
