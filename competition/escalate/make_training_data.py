"""Build Halo training files from scored samples.

  sft:  base-model samples (8 per train item) -> chat rows whose target is the model's own answer,
        its empirical pass rate as confidence, and `escalate` when that rate is below 0.5.
  grpo: SFT-model samples (8 per grpo item) -> offline GRPO groups scored with `reward.reward`.
  distill: teacher (Gemini Neon) answers, verified correct by the checkers -> chat rows with the teacher's
        reasoning; the closing JSON carries the student's own pass rate as confidence (stage 2 recalibrates).
  selfknow: the distilled student's own samples plus the teacher's critique of one of them -> chat rows of
        student reasoning, a "Self-check:" line written by the teacher, then the JSON with the student's
        measured pass rate as confidence (escalate below 0.5).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from reward import ESCALATION_COST, reward

ESCALATE_BELOW = 0.5


def _rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _target(answer, confidence: float, decision: str) -> str:
    return json.dumps({"answer": answer, "confidence": round(confidence, 2), "decision": decision})


def _with_final_json(completion: str, answer, confidence: float, decision: str) -> str | None:
    """The completion's reasoning with its closing JSON line replaced by the calibrated one."""
    cut = completion.rfind('{"answer"')
    if cut < 0:
        cut = completion.rfind("{")
    if cut < 0:
        return None
    reasoning = completion[:cut].rstrip().removesuffix("```json").rstrip()
    return (reasoning + "\n\n" if reasoning else "") + _target(answer, confidence, decision)


def build_sft(scored: list[dict]) -> list[dict]:
    out = []
    for row in scored:
        valid = [(t, p, c) for t, p, c in zip(row["completions"], row["parsed"], row["correct"], strict=True)
                 if p is not None]
        if not valid:
            continue
        pass_rate = sum(row["correct"]) / len(row["correct"])
        confidence = round(pass_rate * 20) / 20
        decision = "escalate" if pass_rate < ESCALATE_BELOW else "answer"
        # Keep the model's own reasoning and answer (a correct one when it has one): SFT teaches self-knowledge,
        # not new skills.
        text, parsed, _ = next((v for v in valid if v[2]), valid[0])
        target = _with_final_json(text, parsed["answer"], confidence, decision)
        if target is None:
            continue
        out.append({"id": row["id"], "domain": row["domain"], "messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": target},
        ]})
    return out


def build_distill(teacher_scored: list[dict], student_scored: list[dict]) -> list[dict]:
    pass_rate = {r["id"]: sum(r["correct"]) / len(r["correct"]) for r in student_scored}
    out = []
    for row in teacher_scored:
        if not row["correct"][0] or row["parsed"][0] is None:
            continue  # only verified-correct teacher reasoning is distilled
        p = pass_rate.get(row["id"], 0.9)  # no student samples yet: the trace is verified correct
        confidence = round(p * 20) / 20
        decision = "escalate" if p < ESCALATE_BELOW else "answer"
        target = _with_final_json(row["completions"][0], row["parsed"][0]["answer"], confidence, decision)
        if target is None:
            continue
        out.append({"id": row["id"], "domain": row["domain"], "messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": target},
        ]})
    return out


def build_selfknow(scored: list[dict], critiques: dict[str, dict]) -> list[dict]:
    out = []
    for row in scored:
        crit = critiques.get(row["id"])
        if crit is None:
            continue
        k = crit["sample_index"]
        text, parsed = row["completions"][k], row["parsed"][k]
        if parsed is None:
            continue
        pass_rate = sum(row["correct"]) / len(row["correct"])
        confidence = round(pass_rate * 20) / 20
        decision = "escalate" if pass_rate < ESCALATE_BELOW else "answer"
        body = _with_final_json(text, parsed["answer"], confidence, decision)
        if body is None:
            continue
        reasoning, final = body.rsplit("\n\n", 1) if "\n\n" in body else ("", body)
        check = crit["self_check"].strip()
        target = "\n\n".join(part for part in (reasoning, check, final) if part)
        out.append({"id": row["id"], "domain": row["domain"], "messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": target},
        ]})
    return out


def frontier_accuracy(scored_frontier: list[dict], split_prefix: str = "dev") -> dict[str, float]:
    hits, totals = defaultdict(int), defaultdict(int)
    for row in scored_frontier:
        if not row["id"].startswith(split_prefix):
            continue
        totals[row["domain"]] += 1
        hits[row["domain"]] += int(row["correct"][0])
    return {d: hits[d] / totals[d] for d in totals}


def build_grpo(scored: list[dict], cost: float, drop_invalid: bool = False) -> list[dict]:
    out = []
    for row in scored:
        keep = [i for i, p in enumerate(row["parsed"]) if p is not None or not drop_invalid]
        row = {**row, "parsed": [row["parsed"][i] for i in keep], "correct": [row["correct"][i] for i in keep],
               "completions": [row["completions"][i] for i in keep]}
        if len(keep) < 2:
            continue
        rewards = [reward(p, c, cost) for p, c in zip(row["parsed"], row["correct"], strict=True)]
        if max(rewards) == min(rewards):
            continue  # a tied group carries no advantage
        out.append({
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "completions": [[{"role": "assistant", "content": c}] for c in row["completions"]],
            "rewards": rewards,
        })
    return out


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sft", "grpo", "distill", "selfknow"])
    ap.add_argument("--scored", required=True, type=Path)
    ap.add_argument("--frontier", type=Path, help="scored frontier answers (needed for grpo)")
    ap.add_argument("--teacher", type=Path, help="scored teacher answers (needed for distill)")
    ap.add_argument("--critiques", type=Path, help="teacher self-checks per item (needed for selfknow)")
    ap.add_argument("--cost", type=float, default=ESCALATION_COST)
    ap.add_argument("--drop-invalid", action="store_true",
                    help="grpo: leave unparseable completions out of each group (their negative updates broke the format)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    scored = _rows(args.scored)
    if args.stage == "sft":
        rows = build_sft(scored)
        esc = sum('"escalate"' in r["messages"][1]["content"] for r in rows)
        print(f"sft rows={len(rows)} escalate_targets={esc} ({esc / max(1, len(rows)):.1%})")
    elif args.stage == "distill":
        rows = build_distill(_rows(args.teacher), scored)
        print(f"distill rows={len(rows)} of {len(_rows(args.teacher))} teacher answers")
    elif args.stage == "selfknow":
        critiques = {c["id"]: c for c in _rows(args.critiques) if "self_check" in c}
        rows = build_selfknow(scored, critiques)
        esc = sum('"escalate"' in r["messages"][1]["content"] for r in rows)
        print(f"selfknow rows={len(rows)} escalate_targets={esc} ({esc / max(1, len(rows)):.1%})")
    else:
        rows = build_grpo(scored, args.cost, args.drop_invalid)
        print(f"grpo groups kept={len(rows)} of {len(scored)}")
    _write(args.out, rows)


if __name__ == "__main__":
    main()
