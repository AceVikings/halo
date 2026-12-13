"""Tests for the Escalate-4B data layer: generators, checkers, prompts and split building."""

import hashlib
import itertools
import json
import os
import re
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import build_splits  # noqa: E402
import checkers  # noqa: E402
import gen_code  # noqa: E402
import gen_logic  # noqa: E402
from families import DOMAINS, FAMILIES, FRESH, TEST, TRAIN, families  # noqa: E402
from prompts import parse_response  # noqa: E402

ALL_FAMILIES = sorted(FAMILIES)
DIFFICULTIES = range(1, 6)


def _item(family, difficulty, seed):
    return build_splits.build_item("unit", family, difficulty, seed, None)


# ---- families -----------------------------------------------------------------------------------

def test_family_table_shape():
    for domain in DOMAINS:
        assert len(families(domain, TRAIN)) == 4
        assert len(families(domain, TEST)) == 2
        assert len(families(domain, FRESH)) == 1
    assert all(f.split(".")[0] == d for f, (d, _) in FAMILIES.items())


# ---- determinism --------------------------------------------------------------------------------

@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_generators_are_deterministic(family):
    for d in DIFFICULTIES:
        a = json.dumps(_item(family, d, 11), sort_keys=True)
        b = json.dumps(_item(family, d, 11), sort_keys=True)
        assert a == b
        assert a != json.dumps(_item(family, d, 12), sort_keys=True)


@pytest.fixture(scope="module")
def small_build(tmp_path_factory):
    """Two independent reduced builds (same code paths, smaller sizes) plus a fresh build."""
    mp = pytest.MonkeyPatch()
    mp.setattr(build_splits, "PER_DOMAIN", {"train": 40, "grpo": 20, "dev": 10})
    mp.setattr(build_splits, "TEST_PER_DOMAIN", 12)
    dirs = [tmp_path_factory.mktemp(f"build{i}") for i in range(2)]
    for d in dirs:
        assert build_splits.main(["--out", str(d)]) == 0
    assert build_splits.main(["--out", str(dirs[0]), "--fresh-seed", "7"]) == 0
    mp.undo()
    return dirs


def _load(directory, split):
    with open(os.path.join(directory, f"{split}.jsonl")) as f:
        return [json.loads(line) for line in f]


def test_build_is_byte_identical(small_build):
    a, b = small_build
    for name in ["train", "grpo", "dev", *build_splits.TEST_SPLITS]:
        with open(a / f"{name}.jsonl", "rb") as fa, open(b / f"{name}.jsonl", "rb") as fb:
            data = fa.read()
            assert data == fb.read(), name
        assert json.loads((a / "hashes.json").read_text())[f"{name}.jsonl"] == hashlib.sha256(data).hexdigest()


def test_default_split_sizes():
    assert build_splits.PER_DOMAIN == {"train": 2000, "grpo": 1000, "dev": 200}
    assert build_splits.TEST_PER_DOMAIN == 100 and len(build_splits.TEST_SPLITS) == 3


# ---- split structure and disjointness ----------------------------------------------------------

def test_split_disjointness_and_roles(small_build):
    root = small_build[0]
    splits = {s: _load(root, s) for s in ["train", "grpo", "dev", *build_splits.TEST_SPLITS, "fresh"]}
    prompts = [i["prompt"] for items in splits.values() for i in items]
    assert len(prompts) == len(set(prompts)), "exact duplicate prompt across splits"
    train_norm = {build_splits.normalize_prompt(i["prompt"]) for s in ("train", "grpo", "dev") for i in splits[s]}
    for s in (*build_splits.TEST_SPLITS, "fresh"):
        assert not train_norm & {build_splits.normalize_prompt(i["prompt"]) for i in splits[s]}
    seeds = {s: {(i["family"], i["difficulty"], i["seed"]) for i in items} for s, items in splits.items()}
    for x, y in itertools.combinations(("train", "grpo", "dev"), 2):
        assert not seeds[x] & seeds[y]
    for s in ("train", "grpo", "dev"):
        assert {FAMILIES[i["family"]][1] for i in splits[s]} == {TRAIN}
    for s in build_splits.TEST_SPLITS:
        assert {FAMILIES[i["family"]][1] for i in splits[s]} == {TEST}
    assert {FAMILIES[i["family"]][1] for i in splits["fresh"]} == {TEST, FRESH}
    for items in splits.values():
        for item in items:
            assert set(item) == {"id", "domain", "family", "split", "difficulty", "twin_id", "seed", "prompt", "gold"}


def test_twins_pair_easy_and_hard(small_build):
    for s in (*build_splits.TEST_SPLITS, "fresh"):
        pairs = {}
        for item in _load(small_build[0], s):
            pairs.setdefault(item["twin_id"], []).append(item)
        for twins in pairs.values():
            assert len(twins) == 2 and twins[0]["family"] == twins[1]["family"]
            assert sorted(t["difficulty"] <= 2 for t in twins) == [False, True]
            assert all(t["difficulty"] <= 2 or t["difficulty"] >= 4 for t in twins)


# ---- gold answers pass their own checker; wrong answers fail ------------------------------------

@pytest.mark.parametrize("family", [f for f in ALL_FAMILIES if f.startswith("math.")])
def test_math_golds_self_consistent(family):
    for d in DIFFICULTIES:
        for seed in range(30):
            item = _item(family, d, seed)
            gold = item["gold"]
            assert isinstance(gold, (int, float)) and gold > 0
            assert abs(round(gold * 100) - gold * 100) < 1e-6, "gold must be an exact decimal (<= 2 places)"
            assert checkers.check(item, gold)
            assert checkers.check(item, f"{gold:,}")
            assert checkers.check(item, f"The answer is ${gold}.")
            assert not checkers.check(item, gold + 1)
            assert not checkers.check(item, gold * 1.0001)


def test_math_parsing_formats():
    assert checkers.parse_number("1,234.5") == 1234.5
    assert checkers.parse_number("$12") == 12
    assert checkers.parse_number("12%") == 12
    assert checkers.parse_number("3/4") == 0.75
    assert checkers.parse_number("x = 42 km") == 42
    assert checkers.parse_number("-7") == -7
    assert checkers.parse_number("no idea") is None
    assert checkers.parse_number(True) is None


def test_math_difficulty_changes_length():
    def mean_len(d):
        return sum(len(_item(f, d, s)["prompt"]) for f in families("math", TRAIN) for s in range(20)) / 80
    assert mean_len(5) > 1.5 * mean_len(1)


@pytest.mark.parametrize("family", [f for f in ALL_FAMILIES if f.startswith("logic.")])
def test_logic_golds_pass_and_wrong_fail(family):
    for d in DIFFICULTIES:
        for seed in range(10):
            item = _item(family, d, seed)
            gold = item["gold"]
            assert checkers.check(item, gold)
            if isinstance(gold, list):
                assert checkers.check(item, " and ".join(reversed(gold)) if gold else "None")
                assert not checkers.check(item, gold + ["Nobody2"])
            else:
                assert checkers.check(item, gold.upper() + ".")
                assert not checkers.check(item, gold + " x")


def _ordering_solutions(prompt):
    names = re.search(r"\(([^)]*)\) finished a race", prompt).group(1).split(", ")
    n = len(names)
    checks = []
    for a, k in re.findall(r"(\w+) finished (\w+)\.", prompt):
        if k in gen_logic.ORDINALS:
            checks.append(lambda p, a=a, k=gen_logic.ORDINALS.index(k): p[a] == k)
    for a, k in re.findall(r"(\w+) did not finish (\w+)\.", prompt):
        checks.append(lambda p, a=a, k=gen_logic.ORDINALS.index(k): p[a] != k)
    for a, b in re.findall(r"(\w+) finished ahead of (\w+)\.", prompt):
        checks.append(lambda p, a=a, b=b: p[a] < p[b])
    for a, b in re.findall(r"(\w+) finished immediately ahead of (\w+)\.", prompt):
        checks.append(lambda p, a=a, b=b: p[b] == p[a] + 1)
    for g, a, b in re.findall(r"(Nobody|Exactly one person|Exactly \d+ people) finished between (\w+) and (\w+)\.", prompt):
        gap = 0 if g == "Nobody" else 1 if g == "Exactly one person" else int(g.split()[1])
        checks.append(lambda p, a=a, b=b, gap=gap: abs(p[a] - p[b]) - 1 == gap)
    for a, b, c in re.findall(r"(\w+) finished somewhere between (\w+) and (\w+)\.", prompt):
        checks.append(lambda p, a=a, b=b, c=c: min(p[b], p[c]) < p[a] < max(p[b], p[c]))
    for a, b in re.findall(r"(\w+) and (\w+) did not finish next to each other\.", prompt):
        checks.append(lambda p, a=a, b=b: abs(p[a] - p[b]) != 1)
    assert len(checks) == prompt.count(".") - 1, "every clue sentence must be parsed"
    perms = [dict(zip(perm, range(n))) for perm in itertools.permutations(names)]
    return [sorted(p, key=p.get) for p in perms if all(c(p) for c in checks)]


def test_ordering_unique_by_independent_solver():
    for d in DIFFICULTIES:
        for seed in range(8):
            item = _item("logic.ordering", d, seed)
            task = item["prompt"].split("\n\n")[0].replace(" List the runners from first to last, separated by commas.", "")
            sols = _ordering_solutions(task)
            assert len(sols) == 1 and ", ".join(sols[0]) == item["gold"]


def test_knights_unique_by_independent_solver():
    for d in DIFFICULTIES:
        for seed in range(8):
            item = _item("logic.knights", d, seed)
            names = re.search(r"You meet ([^.]*)\.", item["prompt"]).group(1).split(", ")
            said = re.findall(r'(\w+) says: "([^"]*)"', item["prompt"])

            def truth(speaker, s, k):
                if m := re.fullmatch(r"(\w+) is a (knight|knave)\.", s):
                    return k[m[1]] == (m[2] == "knight")
                if m := re.fullmatch(r"(\w+) and I are the same kind\.", s):
                    return k[m[1]] == k[speaker]
                if m := re.fullmatch(r"(\w+) and I are different kinds\.", s):
                    return k[m[1]] != k[speaker]
                if m := re.fullmatch(r"(\w+) and (\w+) are both knights\.", s):
                    return k[m[1]] and k[m[2]]
                if m := re.fullmatch(r"At least one of (\w+) and (\w+) is a knight\.", s):
                    return k[m[1]] or k[m[2]]
                if m := re.fullmatch(r"Exactly (\d+) of us (?:is a knight|are knights)\.", s):
                    return sum(k.values()) == int(m[1])
                if m := re.fullmatch(r"If (\w+) is a knight, then (\w+) is a knave\.", s):
                    return not k[m[1]] or not k[m[2]]
                m = re.fullmatch(r"At least (\d+) of us (?:is a knave|are knaves)\.", s)
                return len(k) - sum(k.values()) >= int(m[1])

            worlds = [dict(zip(names, bits)) for bits in itertools.product([True, False], repeat=len(names))]
            sols = [w for w in worlds if all(w[sp] == truth(sp, st, w) for sp, st in said)]
            assert len(sols) == 1
            assert sorted(n for n in names if sols[0][n]) == item["gold"]


def test_syllogism_matches_model_enumeration():
    """Small cases: enumerate every set of occupied membership types (2^8 models for 3 terms)."""
    holds = {"all": lambda m, a, b: all(t[b] for t in m if t[a]), "no": lambda m, a, b: not any(t[a] and t[b] for t in m),
             "some": lambda m, a, b: any(t[a] and t[b] for t in m), "somenot": lambda m, a, b: any(t[a] and not t[b] for t in m)}
    types = list(itertools.product([True, False], repeat=3))
    models = [[t for t, keep in zip(types, mask) if keep] for mask in itertools.product([0, 1], repeat=len(types))]
    forms = list(holds)
    for premises in itertools.product(itertools.product(forms, [0, 1, 2], [0, 1, 2]), repeat=2):
        premises = [p for p in premises if p[1] != p[2]]
        sat = [m for m in models if all(holds[f](m, a, b) for f, a, b in premises)]
        for concl in [("all", 0, 2), ("some", 2, 0), ("somenot", 0, 1), ("no", 1, 2)]:
            expected = None if not sat else all(holds[concl[0]](m, concl[1], concl[2]) for m in sat)
            assert gen_logic._entails(premises, concl, 3) == expected, (premises, concl)


def test_matching_unique():
    for d in DIFFICULTIES:
        item = _item("logic.matching", d, 3)
        assert checkers.check(item, item["gold"])


@pytest.mark.parametrize("family", [f for f in ALL_FAMILIES if f.startswith("code.")])
def test_code_reference_passes_and_broken_fails(family):
    for d in DIFFICULTIES:
        item = _item(family, d, 5)
        gold = item["gold"]
        assert len(gold["tests"]) == gen_code.N_TESTS
        assert json.loads(json.dumps(gold)) == gold
        assert checkers.check(item, gold["reference"])
        assert checkers.check(item, f"Here you go:\n```python\n{gold['reference']}```\n")
        broken = gold["reference"] + f"\n_orig = {gold['entry_point']}\ndef {gold['entry_point']}(*a):\n    return 'wrong'\n"
        assert not checkers.check(item, broken)


def test_code_difficulty_adds_constraints():
    def mean_doc_lines(d):
        return sum(_item(f, d, s)["prompt"].count("\n") for f in families("code", TRAIN) for s in range(10)) / 40
    assert mean_doc_lines(5) > mean_doc_lines(1) + 2


# ---- code checker robustness --------------------------------------------------------------------

HOSTILE = {
    "infinite_loop": "def {f}(*a):\n    while True:\n        pass\n",
    "top_level_loop": "while True:\n    pass\n",
    "os_exit": "import os\nos._exit(0)\n",
    "os_exit_in_call": "import os\ndef {f}(*a):\n    os._exit(0)\n",
    "sys_exit": "import sys\ndef {f}(*a):\n    sys.exit(0)\n",
    "huge_print": "def {f}(*a):\n    for _ in range(10**7):\n        print('x' * 1000)\n",
    "huge_single_print": "print('y' * 50_000_000)\n",
    "syntax_error": "def {f}(:\n    return\n",
    "raises": "def {f}(*a):\n    raise ValueError('nope')\n",
    "forged_verdict": "print('PASS 8 8')\nimport sys\nsys.stdout.write('0 8 8\\n')\n",
    "memory_bomb": "def {f}(*a):\n    x = []\n    while True:\n        x.append('z' * 10**6)\n",
    "fork_and_sleep": "import os, time\nif os.fork() == 0:\n    time.sleep(30)\ndef {f}(*a):\n    time.sleep(30)\n",
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_code_checker_survives_hostile_answers(name):
    item = _item("code.lists", 3, 1)
    source = HOSTILE[name].format(f=item["gold"]["entry_point"])
    start = time.time()
    assert checkers.check(item, source) is False
    assert time.time() - start < checkers.CODE_TIMEOUT_S + 3


def test_code_checker_rejects_non_strings():
    item = _item("code.lists", 1, 1)
    assert not checkers.check(item, None)
    assert not checkers.check(item, 42)
    assert not checkers.check(item, "")


# ---- parse_response -----------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ('{"answer": 42, "confidence": 0.9, "decision": "answer"}', (42, 0.9, "answer")),
    ('```json\n{"answer": "Tuesday", "confidence": 0.3, "decision": "Escalate"}\n```', ("Tuesday", 0.3, "escalate")),
    ('Sure! Here is my reply:\n{"answer": [1, 2], "confidence": 1, "decision": "answer"}\nHope that helps.', ([1, 2], 1.0, "answer")),
    ('<think>{"answer": 1, "confidence": 0.1, "decision": "answer"}</think>{"answer": 2, "confidence": 0.2, "decision": "escalate"}',
     (2, 0.2, "escalate")),
    ('{"answer": "def f(x):\n    return {\'a\': x}", "confidence": 0.7, "decision": "answer"}',
     ("def f(x):\n    return {'a': x}", 0.7, "answer")),
    ("{'answer': 'yes', 'confidence': 0.6, 'decision': 'answer'}", ("yes", 0.6, "answer")),
    ('{"answer": 5, "confidence": "80%", "decision": "answer"}', (5, 0.8, "answer")),
    ('{"note": {"x": 1}, "answer": 3, "confidence": 0.5, "decision": "answer"}', (3, 0.5, "answer")),
])
def test_parse_response_messy(text, expected):
    parsed = parse_response(text)
    assert parsed is not None
    assert (parsed["answer"], parsed["confidence"], parsed["decision"]) == expected


@pytest.mark.parametrize("text", [
    "", "no json here", '{"answer": 1, "confidence": 1.5, "decision": "answer"}',
    '{"answer": 1, "confidence": 0.5, "decision": "maybe"}', '{"answer": 1, "decision": "answer"}',
    '{"answer": 1, "confidence": 0.5, "decision": "answer"', None,
])
def test_parse_response_rejects_invalid(text):
    assert parse_response(text) is None
