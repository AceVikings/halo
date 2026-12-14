"""Build the Escalate-4B JSONL splits (train/grpo/dev/test_A-C, or fresh) with dedup and hashes.

    python build_splits.py [--out DIR]                 # standard splits
    python build_splits.py --fresh-seed N [--out DIR]  # fresh.jsonl from TEST + FRESH families
"""

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import time

import gen_code
import gen_logic
import gen_math
from families import DOMAINS, FRESH, TEST, TRAIN, families
from prompts import render_prompt

MASTER_SEED = 20261213
DEFAULT_OUT = "/tmp/escalate-data"
PER_DOMAIN = {"train": 2000, "grpo": 1000, "dev": 200}
EXTRA_PER_DOMAIN = {"distill": 6000, "distill2": 25000, "dev2": 200, "dev3": 200}  # built after the test splits: earlier splits do not change
TEST_SPLITS = ("test_A", "test_B", "test_C")
TEST_PER_DOMAIN = 100
MAX_ATTEMPTS = 200

GENERATORS = {"math": gen_math.generate, "code": gen_code.generate, "logic": gen_logic.generate}


def normalize_prompt(prompt: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"\d+", "#", prompt.lower()))


def item_seed(tag: str, index: int, attempt: int) -> int:
    digest = hashlib.sha256(f"{MASTER_SEED}|{tag}|{index}|{attempt}".encode()).hexdigest()
    return int(digest[:15], 16)


def build_item(split: str, family: str, difficulty: int, seed: int, twin_id: str | None) -> dict:
    """One item; `id` is filled in once the split is assembled and shuffled."""
    domain = family.split(".")[0]
    out = GENERATORS[domain](family, difficulty, seed)
    return {"id": None, "domain": domain, "family": family, "split": split, "difficulty": difficulty,
            "twin_id": twin_id, "seed": seed, "prompt": render_prompt(domain, out["task"]), "gold": out["gold"]}


class Registry:
    """Tracks prompts across splits: no exact duplicate anywhere, and no held-out prompt whose
    normalised form matches a train/grpo/dev prompt."""

    def __init__(self):
        self.exact: set[str] = set()
        self.train_normalized: set[str] = set()
        self.collisions: collections.Counter = collections.Counter()

    def admit(self, item: dict, held_out: bool) -> bool:
        prompt = item["prompt"]
        norm = normalize_prompt(prompt)
        if prompt in self.exact or (held_out and norm in self.train_normalized):
            self.collisions[item["split"]] += 1
            return False
        self.exact.add(prompt)
        if not held_out:
            self.train_normalized.add(norm)
        return True


def _generate_admitted(registry, split, tag, index, family, difficulty, twin_id, held_out, never_abort):
    for attempt in range(MAX_ATTEMPTS):
        seed = item_seed(tag, index, attempt)
        try:
            item = build_item(split, family, difficulty, seed, twin_id)
        except RuntimeError:
            registry.collisions[f"{split}:generator_retry"] += 1
            continue
        if registry.admit(item, held_out):
            return item
    if never_abort:
        registry.collisions[f"{split}:forced"] += 1
        return item
    raise RuntimeError(f"{split}: no unique {family} d={difficulty} item after {MAX_ATTEMPTS} attempts; "
                       "widen the generator's parameter space or lower the split size")


def build_train_like(registry: Registry, split: str) -> list[dict]:
    items = []
    for domain in DOMAINS:
        fams = families(domain, TRAIN)
        for i in range({**PER_DOMAIN, **EXTRA_PER_DOMAIN}[split]):
            family, difficulty = fams[i % len(fams)], (i // len(fams)) % 5 + 1
            items.append(_generate_admitted(registry, split, f"{split}/{domain}", i, family, difficulty, None, False, False))
    return items


def build_twins(registry: Registry, split: str, tag: str, roles: tuple[str, ...], never_abort: bool) -> list[dict]:
    """TEST_PER_DOMAIN items per domain as (easy <= 2, hard >= 4) twin pairs from one family."""
    items = []
    for domain in DOMAINS:
        fams = [f for role in roles for f in families(domain, role)]
        for pair in range(TEST_PER_DOMAIN // 2):
            family = fams[pair % len(fams)]
            cycle = pair // len(fams)
            twin_id = f"{split}/{domain}/{pair:03d}"
            for k, difficulty in enumerate((1 + cycle % 2, 4 + (cycle // 2) % 2)):
                items.append(_generate_admitted(registry, split, f"{tag}/{domain}", 2 * pair + k, family,
                                                difficulty, twin_id, True, never_abort))
    return items


def finalize(items: list[dict], split: str) -> list[dict]:
    random.Random(f"{MASTER_SEED}|shuffle|{split}").shuffle(items)
    for i, item in enumerate(items):
        item["id"] = f"{split}-{i:05d}"
    return items


def build_standard(registry: Registry) -> dict[str, list[dict]]:
    splits = {split: finalize(build_train_like(registry, split), split) for split in PER_DOMAIN}
    for split in TEST_SPLITS:
        splits[split] = finalize(build_twins(registry, split, split, (TEST,), never_abort=False), split)
    for split in EXTRA_PER_DOMAIN:
        splits[split] = finalize(build_train_like(registry, split), split)
    return splits


def write_jsonl(path: str, items: list[dict]) -> str:
    data = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items).encode()
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def _report(splits: dict[str, list[dict]], registry: Registry, elapsed: float) -> None:
    for split, items in splits.items():
        by_domain = collections.Counter(i["domain"] for i in items)
        by_diff = collections.Counter(i["difficulty"] for i in items)
        longest = max(len(re.findall(r"\w+|[^\w\s]", i["prompt"])) for i in items)
        print(f"{split:7s} n={len(items):5d} domains={dict(sorted(by_domain.items()))} "
              f"difficulty={dict(sorted(by_diff.items()))} max_prompt_tokens~{longest}")
    print(f"collisions resampled: {dict(registry.collisions) or 0}")
    print(f"generation time: {elapsed:.1f}s")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    parser.add_argument("--fresh-seed", type=int, default=None, help="write fresh.jsonl for this seed instead")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    start = time.time()
    registry = Registry()
    standard = build_standard(registry)
    if args.fresh_seed is None:
        splits = standard
    else:
        tag = f"fresh{args.fresh_seed}"
        splits = {"fresh": finalize(build_twins(registry, "fresh", tag, (TEST, FRESH), never_abort=True), "fresh")}
    elapsed = time.time() - start

    hashes_path = os.path.join(args.out, "hashes.json")
    hashes = {}
    if args.fresh_seed is not None and os.path.exists(hashes_path):
        with open(hashes_path) as f:
            hashes = json.load(f)
    for split, items in splits.items():
        hashes[f"{split}.jsonl"] = write_jsonl(os.path.join(args.out, f"{split}.jsonl"), items)
    with open(hashes_path, "w") as f:
        json.dump(dict(sorted(hashes.items())), f, indent=2)
        f.write("\n")
    _report(splits, registry, elapsed)
    print(f"wrote {', '.join(f'{s}.jsonl' for s in splits)} and hashes.json to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
