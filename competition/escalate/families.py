"""Family table for Escalate-4B: one place that says which template family goes to which split.

TRAIN families feed train/grpo/dev. TEST families feed test_A/B/C (and fresh).
FRESH families appear only in `build_splits.py --fresh-seed N`.
"""

import random

TRAIN, TEST, FRESH = "train", "test", "fresh"

FAMILIES: dict[str, tuple[str, str]] = {
    # family id:            (domain, role)
    "math.percent":         ("math", TRAIN),   # chained markups / discounts / tax
    "math.rates":           ("math", TRAIN),   # speed, time, distance legs
    "math.units":           ("math", TRAIN),   # mixed-unit add/remove/split
    "math.interest":        ("math", TRAIN),   # simple + compound growth
    "math.counting":        ("math", TEST),    # combinatorics, brute-force counted
    "math.mixture":         ("math", TEST),    # ratios and solution mixing
    "math.work":            ("math", FRESH),   # joint work rates
    "code.strings":         ("code", TRAIN),   # string transform pipelines
    "code.lists":           ("code", TRAIN),   # integer-list pipelines
    "code.counting":        ("code", TRAIN),   # dict / frequency tasks
    "code.numtheory":       ("code", TRAIN),   # filtered integer ranges
    "code.intervals":       ("code", TEST),    # merging / coverage / overlap
    "code.parsing":         ("code", TEST),    # key-value, durations, expressions
    "code.matrix":          ("code", FRESH),   # grids: spiral, islands, peaks
    "logic.ordering":       ("logic", TRAIN),  # linear ordering, unique by brute force
    "logic.knights":        ("logic", TRAIN),  # knights and knaves
    "logic.weekday":        ("logic", TRAIN),  # weekday N days later / from a date
    "logic.boolean":        ("logic", TRAIN),  # evaluate boolean formulas
    "logic.matching":       ("logic", TEST),   # attribute-assignment grid puzzle
    "logic.syllogism":      ("logic", TEST),   # categorical syllogisms, model-checked
    "logic.calendar":       ("logic", FRESH),  # days between dates, weekday counts
}

DOMAINS = ("math", "code", "logic")


def families(domain: str, role: str) -> list[str]:
    return [f for f, (d, r) in FAMILIES.items() if d == domain and r == role]


def domain_of(family: str) -> str:
    return FAMILIES[family][0]


def rng_for(family: str, difficulty: int, seed: int) -> random.Random:
    """Deterministic RNG (str seeds hash with SHA-512, stable across runs and platforms)."""
    return random.Random(f"{family}|{difficulty}|{seed}")


NAMES = [
    "Ava", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivan", "Jade", "Kofi", "Lena",
    "Milo", "Nora", "Omar", "Pia", "Quinn", "Rosa", "Sami", "Tara", "Uma", "Vic", "Wren",
    "Xavi", "Yara", "Zane", "Ines", "Leo", "Mei", "Raj",
]
