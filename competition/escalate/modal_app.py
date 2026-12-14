"""Escalate-4B pipeline on Modal: vLLM sampling, Halo SFT and offline GRPO, and scoring.

Every training step runs Halo's own entry scripts inside the pinned Halo 1.3.0 Hopper image.
Usage examples (from competition/escalate):
    modal run modal_app.py::upload --local-dir /tmp/escalate-data
    modal run modal_app.py::sample --model Qwen/Qwen3-4B-Instruct-2507 --src data/train.jsonl --dst gen/base_train.jsonl --n 8
    modal run modal_app.py::train --method sft --config configs/sft.yaml
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

APP_NAME = "escalate"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ROOT = Path("/mnt/esc")
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
HERE = Path(__file__).parent

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("escalate-runs", create_if_missing=True, version=2)

halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{ROOT}/hf",
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": str(ROOT),
        }
    )
    .add_local_dir(HERE, "/opt/escalate", ignore=["__pycache__", "*.pyc"])
)

# Sampling only (no weight sync), so a stock vLLM wheel is enough; Halo's vLLM image is for RL serving.
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1")
    .env({"HF_HOME": f"{ROOT}/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_dir(HERE, "/opt/escalate", ignore=["__pycache__", "*.pyc"])
)

score_image = modal.Image.debian_slim(python_version="3.12").add_local_dir(
    HERE, "/opt/escalate", ignore=["__pycache__", "*.pyc"]
)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _vllm_view(ckpt: Path) -> str:
    """A symlinked view of a Halo checkpoint whose config vLLM's transformers 4.x reads correctly.

    Halo saves with transformers 5, which keeps RoPE under `rope_parameters`; transformers 4 only reads the
    top-level `rope_theta` and would silently fall back to its default, corrupting every generation.
    """
    view = Path("/tmp/vllm-view") / ckpt.name
    view.mkdir(parents=True, exist_ok=True)
    for f in ckpt.iterdir():
        if f.name != "config.json" and not (view / f.name).exists():
            (view / f.name).symlink_to(f)
    cfg = json.loads((ckpt / "config.json").read_text())
    rope = cfg.get("rope_parameters") or {}
    if "rope_theta" not in cfg and "rope_theta" in rope:
        cfg["rope_theta"] = rope["rope_theta"]
        cfg["rope_scaling"] = None if rope.get("rope_type", "default") == "default" else rope
    (view / "config.json").write_text(json.dumps(cfg))
    return str(view)


@app.function(image=score_image, volumes={ROOT: volume}, timeout=1800)
def put_files(files: dict[str, str]) -> list[str]:
    """Write small text files (data, configs) onto the volume."""
    for rel, text in files.items():
        dst = ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    volume.commit()
    return sorted(files)


@app.function(
    image=vllm_image,
    gpu="H100",
    volumes={ROOT: volume},
    timeout=3 * 3600,
)
def vllm_sample(
    model: str,
    src: str,
    dst: str,
    n: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_model_len: int = 4096,
    enable_thinking: bool = False,
    seed: int = 0,
) -> dict:
    """Sample `n` completions per prompt with vLLM; write rows with a `completions` list."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    model_path = str(ROOT / model) if model.startswith("checkpoints/") else model
    if model.startswith("checkpoints/"):
        model_path = _vllm_view(Path(model_path))
    items = _read_jsonl(ROOT / src)
    # Halo saves the tokenizer config with transformers 5; the checkpoint's tokenizer is the base model's own.
    tokenizer = BASE_MODEL if model.startswith("checkpoints/") else None
    llm = LLM(model=model_path, tokenizer=tokenizer, max_model_len=max_model_len, gpu_memory_utilization=0.9, seed=seed)
    params = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                            max_tokens=max_tokens, seed=seed)
    convs = [[{"role": "user", "content": it["prompt"]}] for it in items]
    outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": enable_thinking}, use_tqdm=False)
    rows = []
    for it, out in zip(items, outs, strict=True):
        rows.append({**it, "completions": [o.text for o in out.outputs],
                     "finish": [o.finish_reason for o in out.outputs]})
    _write_jsonl(ROOT / dst, rows)
    volume.commit()
    return {"rows": len(rows), "dst": dst}


@app.function(image=score_image, volumes={ROOT: volume}, timeout=3600, cpu=8)
def score_file(src: str, dst: str) -> dict:
    """Check every completion of every row with the item's checker (runs model code in subprocesses)."""
    import sys
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, "/opt/escalate")
    from checkers import check  # noqa: PLC0415
    from prompts import parse_response  # noqa: PLC0415

    rows = _read_jsonl(ROOT / src)

    def score_row(row: dict) -> dict:
        parsed = [parse_response(c) for c in row["completions"]]
        correct = [bool(p is not None and check(row, p.get("answer"))) for p in parsed]
        return {**row, "parsed": parsed, "correct": correct}

    with ThreadPoolExecutor(max_workers=16) as pool:
        scored = list(pool.map(score_row, rows))
    _write_jsonl(ROOT / dst, scored)
    volume.commit()
    n = sum(len(r["correct"]) for r in scored)
    acc = sum(sum(r["correct"]) for r in scored) / max(1, n)
    return {"rows": len(scored), "completions": n, "accuracy": round(acc, 4), "dst": dst}


@app.function(image=halo_image, gpu="H100", volumes={ROOT: volume}, timeout=6 * 3600)
def halo_train(method: str, config_rel: str) -> int:
    """Run a Halo entry script (`sft` or `grpo/offline`) on a YAML config stored on the volume."""
    import os

    for sub in ("hf/datasets", "checkpoints", "logs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    script = {"sft": "scripts/training/sft.py", "offline_grpo": "scripts/training/grpo/offline.py"}[method]
    log_path = ROOT / "logs" / f"{Path(config_rel).stem}.log"
    with log_path.open("w") as log:
        proc = subprocess.run(["python", script, str(ROOT / config_rel)], stdout=log,
                              stderr=subprocess.STDOUT, check=False)
    volume.commit()
    return proc.returncode


@app.function(image=halo_image, gpu="H100", volumes={ROOT: volume}, timeout=2 * 3600)
def halo_eval(model: str, tag: str, extra_args: list[str]) -> str:
    """Run eval.py inside the Halo image (the judges' environment) and keep its report on the volume."""
    model_path = str(ROOT / model) if model.startswith("checkpoints/") else model
    out = ROOT / "eval" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(["python", "/opt/escalate/eval.py", "--model", model_path, "--data", str(ROOT / "data"),
                           "--out", str(out), *extra_args], capture_output=True, text=True, check=False)
    volume.commit()
    return proc.stdout[-4000:] + proc.stderr[-3000:]


@app.function(image=score_image, volumes={ROOT: volume}, timeout=600)
def read_file(rel: str, tail: int = 0) -> str:
    """Return a file from the volume (optionally only its last `tail` lines)."""
    volume.reload()
    text = (ROOT / rel).read_text()
    return "\n".join(text.splitlines()[-tail:]) if tail else text


hub_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.34")


@app.function(image=hub_image, volumes={ROOT: volume}, timeout=3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": __import__("os").environ.get("HF_TOKEN", "")})])
def push_to_hub(ckpt: str, repo_id: str) -> str:
    """Publish a Halo checkpoint: weights, config with top-level rope_theta, the base model's tokenizer files."""
    import shutil  # noqa: PLC0415

    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415

    src, out = ROOT / ckpt, Path("/tmp/release")
    out.mkdir(parents=True, exist_ok=True)
    for f in ("model.safetensors", "generation_config.json", "chat_template.jinja"):
        shutil.copy(src / f, out / f)
    cfg = json.loads((src / "config.json").read_text())
    rope = cfg.get("rope_parameters") or {}
    cfg.setdefault("rope_theta", rope.get("rope_theta", 5000000))
    cfg.setdefault("rope_scaling", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(hf_hub_download(BASE_MODEL, f), out / f)
    commit = HfApi().upload_folder(repo_id=repo_id, folder_path=str(out), commit_message=f"Weights from {ckpt}")
    return str(commit)


@app.local_entrypoint()
def publish(ckpt: str, repo_id: str) -> None:
    print(push_to_hub.remote(ckpt, repo_id))


@app.local_entrypoint()
def upload(local_dir: str, prefix: str = "data") -> None:
    files = {f"{prefix}/{p.name}": p.read_text() for p in Path(local_dir).iterdir() if p.is_file()}
    print(put_files.remote(files))


@app.local_entrypoint()
def sample(model: str, src: str, dst: str, n: int = 1, temperature: float = 0.0, max_tokens: int = 512,
           enable_thinking: bool = False, max_model_len: int = 4096) -> None:
    print(vllm_sample.remote(model, src, dst, n, temperature, max_tokens, max_model_len, enable_thinking))


@app.local_entrypoint()
def score(src: str, dst: str) -> None:
    print(score_file.remote(src, dst))


@app.local_entrypoint()
def evaluate(model: str, tag: str, args: str = "") -> None:
    print(halo_eval.remote(model, tag, args.split()))


@app.local_entrypoint()
def train(method: str, config: str) -> None:
    rel = f"configs/{Path(config).name}"
    put_files.remote({rel: Path(config).read_text()})
    rc = halo_train.remote(method, rel)
    print("returncode", rc)
    print(read_file.remote(f"logs/{Path(config).stem}.log", tail=60))
