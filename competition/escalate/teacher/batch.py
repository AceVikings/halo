"""Answer every item of a JSONL file with Gemini Neon (16 threads, resumable)."""
import json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from neon import generate, MODEL

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
items = [json.loads(l) for l in src.open()]
done = {json.loads(l)["id"] for l in dst.open()} if dst.exists() else set()
todo = [it for it in items if it["id"] not in done]
print(f"{len(done)} done, {len(todo)} to go", flush=True)

def one(it):
    try:
        out = generate(it["prompt"], thinking="low", max_tokens=8192)
        return {**it, "completions": [out["text"]], "thoughts": out["thoughts"], "model": MODEL, "usage": out["usage"]}
    except Exception as e:  # keep going; failed rows are retried on the next run
        return {"id": it["id"], "error": str(e)[:200]}

n = 0
with dst.open("a") as f, ThreadPoolExecutor(int(__import__("os").environ.get("THREADS", "16"))) as pool:
    for fut in as_completed([pool.submit(one, it) for it in todo]):
        row = fut.result()
        if "error" in row:
            print("ERR", row["id"], row["error"], flush=True); continue
        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
        if n % 100 == 0: print(f"{n}/{len(todo)}", flush=True)
print("finished", n, flush=True)
