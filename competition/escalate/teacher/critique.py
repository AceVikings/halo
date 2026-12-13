"""Teacher (Gemini Neon) self-checks of the student's own attempts. Resumable; THREADS env sets parallelism.

usage: python -I critique.py <scored_student_samples.jsonl> <out_critiques.jsonl>
"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from neon import generate

WRONG = """A small model attempted the task below. Automatic tests show its attempt is WRONG.
Write the small model's own "Self-check:" line: one or two sentences, in the first person, that point to the specific step, assumption or missing check that makes this attempt unreliable, and conclude that it should hand the task to a stronger model.
Do NOT state or hint at the correct answer or the correct fix. Output only the line, starting with "Self-check:".

TASK:
{task}

ATTEMPT:
{attempt}"""

RIGHT = """A small model attempted the task below. Automatic tests show its attempt is CORRECT. On tasks like this it is right about {k} times out of 8.
Write the small model's own "Self-check:" line: one sentence, in the first person, naming the key step it verified{doubt}.
Do not mention tests. Output only the line, starting with "Self-check:"."

TASK:
{task}

ATTEMPT:
{attempt}"""


def task_text(prompt: str) -> str:
    return prompt.split("\n\nThink step by step")[0]


def pick(row):
    """(sample_index, kind) for one item, or None."""
    valid = [i for i, p in enumerate(row["parsed"]) if p is not None]
    if not valid:
        return None
    k = sum(row["correct"])
    if k < 4:
        wrong = [i for i in valid if not row["correct"][i]]
        return (wrong[0], "wrong") if wrong else None
    right = [i for i in valid if row["correct"][i]]
    return (right[0], "right") if right else None


def leaks(check: str, gold) -> bool:
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        return re.search(rf"(?<![\d.]){re.escape(str(gold))}(?![\d])", check) is not None
    if isinstance(gold, str) and len(gold) >= 3:
        return gold.lower() in check.lower()
    return False


def one(row):
    choice = pick(row)
    if choice is None:
        return None
    i, kind = choice
    k = sum(row["correct"])
    attempt = row["completions"][i][-3000:]
    if kind == "wrong":
        prompt = WRONG.format(task=task_text(row["prompt"]), attempt=attempt)
    else:
        doubt = "" if k == 8 else ", and what remains slightly uncertain"
        prompt = RIGHT.format(task=task_text(row["prompt"]), attempt=attempt, k=k, doubt=doubt)
    out = generate(prompt, thinking="low", max_tokens=2048)["text"].strip()
    m = re.search(r"Self-check:.*", out, re.S)
    if not m:
        return None
    check = " ".join(m.group(0).split())[:400]
    if kind == "wrong" and leaks(check, row["gold"]):
        return {"id": row["id"], "dropped": "leak"}
    return {"id": row["id"], "sample_index": i, "kind": kind, "pass_k": k, "self_check": check}


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    done = {json.loads(l)["id"] for l in dst.open()} if dst.exists() else set()
    rows = [r for r in (json.loads(l) for l in src.open()) if r["id"] not in done]
    print(f"{len(done)} done, {len(rows)} to go", flush=True)
    n = 0
    with dst.open("a") as f, ThreadPoolExecutor(int(os.environ.get("THREADS", "64"))) as pool:
        for fut in as_completed([pool.submit(one, r) for r in rows]):
            try:
                res = fut.result()
            except Exception as e:  # retried on the next run
                print("ERR", str(e)[:160], flush=True); continue
            if res:
                f.write(json.dumps(res) + "\n"); f.flush()
            n += 1
            if n % 500 == 0:
                print(f"{n}/{len(rows)}", flush=True)
    print("finished", n, flush=True)


if __name__ == "__main__":
    main()
