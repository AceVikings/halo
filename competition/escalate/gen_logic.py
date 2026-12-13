"""Logic puzzles whose answers are verified by brute-force solvers.

`generate(family, difficulty, seed)` returns {"task": str, "gold": str | list[str]}. A str gold is
matched as a normalised token sequence, a list gold as a set (an empty list means "none").
Ordering, knights and matching puzzles are resampled until exactly one solution exists.
"""

import datetime
import itertools

from families import NAMES, rng_for

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]
MAX_TRIES = 500
MATCH_CAP = 200  # solution-count cap while adding clues; redundant clues are pruned afterwards


def _date_text(d: datetime.date) -> str:
    return f"{d.strftime('%B')} {d.day}, {d.year}"


# ---- ordering ----------------------------------------------------------------------------------

def _ordering_clues(rng, names, pos, d):
    """One random clue that is true for the hidden order `pos` (name -> 0-based place)."""
    n = len(names)
    a, b, c = rng.sample(names, 3)
    kinds = ["before", "before", "not_place", "gap", "between", "not_adjacent"] if d >= 4 else \
            ["place", "before", "immediately", "not_place", "gap"]
    kind = rng.choice(kinds)
    if kind == "place":
        return f"{a} finished {ORDINALS[pos[a]]}.", lambda p, a=a, k=pos[a]: p[a] == k
    if kind == "before":
        a, b = sorted([a, b], key=pos.get)
        return f"{a} finished ahead of {b}.", lambda p, a=a, b=b: p[a] < p[b]
    if kind == "immediately":
        follower = [x for x in names if pos[x] == pos[a] + 1]
        if not follower:
            return None
        return f"{a} finished immediately ahead of {follower[0]}.", lambda p, a=a, b=follower[0]: p[b] == p[a] + 1
    if kind == "not_place":
        k = rng.choice([i for i in range(n) if i != pos[a]])
        return f"{a} did not finish {ORDINALS[k]}.", lambda p, a=a, k=k: p[a] != k
    if kind == "gap":
        g = abs(pos[a] - pos[b]) - 1
        word = "nobody" if g == 0 else ("exactly one person" if g == 1 else f"exactly {g} people")
        return f"{word.capitalize()} finished between {a} and {b}.", lambda p, a=a, b=b, g=g: abs(p[a] - p[b]) - 1 == g
    if kind == "between":
        if not (pos[b] < pos[a] < pos[c] or pos[c] < pos[a] < pos[b]):
            return None
        return f"{a} finished somewhere between {b} and {c}.", lambda p, a=a, b=b, c=c: min(p[b], p[c]) < p[a] < max(p[b], p[c])
    if abs(pos[a] - pos[b]) == 1:
        return None
    return f"{a} and {b} did not finish next to each other.", lambda p, a=a, b=b: abs(p[a] - p[b]) != 1


def _ordering(rng, d):
    n = {1: 3, 2: 4, 3: 5, 4: 6, 5: 7}[d]
    names = rng.sample(NAMES, n)
    order = rng.sample(names, n)
    pos = {x: i for i, x in enumerate(order)}
    candidates = [dict(zip(perm, range(n))) for perm in itertools.permutations(names)]
    clues = []
    while len(candidates) > 1:
        clue = _ordering_clues(rng, names, pos, d)
        if clue is None:
            continue
        kept = [p for p in candidates if clue[1](p)]
        if len(kept) < len(candidates):
            clues.append(clue)
            candidates = kept
    all_perms = [dict(zip(perm, range(n))) for perm in itertools.permutations(names)]
    for clue in rng.sample(clues, len(clues)):  # drop redundant clues so the solver must use each one
        rest = [c for c in clues if c is not clue]
        if sum(all(f(p) for _, f in rest) for p in all_perms) == 1:
            clues = rest
    assert sum(all(f(p) for _, f in clues) for p in all_perms) == 1
    task = (f"{n} runners ({', '.join(sorted(names))}) finished a race with no ties. " + " ".join(t for t, _ in clues)
            + " List the runners from first to last, separated by commas.")
    return task, ", ".join(order)


# ---- knights and knaves ------------------------------------------------------------------------

def _knight_statement(rng, speaker, names, d):
    others = [x for x in names if x != speaker]
    x = rng.choice(others)
    y = rng.choice([o for o in others if o != x] or [x])
    kinds = ["is_knave", "is_knight", "same", "different"] + (["both", "either"] if d >= 2 else []) + \
            (["exactly", "if_then", "at_least_knaves"] if d >= 4 else [])
    kind = rng.choice(kinds)
    if kind == "is_knave":
        return f"{x} is a knave.", lambda k: not k[x]
    if kind == "is_knight":
        return f"{x} is a knight.", lambda k: k[x]
    if kind == "same":
        return f"{x} and I are the same kind.", lambda k: k[x] == k[speaker]
    if kind == "different":
        return f"{x} and I are different kinds.", lambda k: k[x] != k[speaker]
    if kind == "both" and x != y:
        return f"{x} and {y} are both knights.", lambda k: k[x] and k[y]
    if kind == "either" and x != y:
        return f"At least one of {x} and {y} is a knight.", lambda k: k[x] or k[y]
    if kind == "exactly":
        m = rng.randint(0, len(names))
        return f"Exactly {m} of us {'is a knight' if m == 1 else 'are knights'}.", lambda k, m=m: sum(k.values()) == m
    if kind == "if_then" and x != y:
        return f"If {x} is a knight, then {y} is a knave.", lambda k: (not k[x]) or (not k[y])
    m = rng.randint(1, len(names) - 1)
    return f"At least {m} of us {'is a knave' if m == 1 else 'are knaves'}.", lambda k, m=m: len(k) - sum(k.values()) >= m


def _knights(rng, d):
    n = {1: 2, 2: 3, 3: 3, 4: 4, 5: 5}[d]
    names = rng.sample(NAMES, n)
    for _ in range(MAX_TRIES):
        statements = [(s, _knight_statement(rng, s, names, d)) for s in names]
        worlds = [dict(zip(names, bits)) for bits in itertools.product([True, False], repeat=n)]
        sols = [w for w in worlds if all(w[s] == f(w) for s, (_, f) in statements)]
        if len(sols) == 1:
            break
    else:
        raise RuntimeError("no unique knights puzzle")
    lines = " ".join(f'{s} says: "{t}"' for s, (t, _) in statements)
    task = (f"On an island, knights always tell the truth and knaves always lie. You meet {', '.join(names)}. {lines} "
            "Who are the knights? List their names separated by commas, or answer none.")
    return task, sorted(x for x in names if sols[0][x])


# ---- weekday -----------------------------------------------------------------------------------

def _weekday(rng, d):
    name = rng.choice(NAMES)
    start = rng.randrange(7)
    if d <= 3:
        n = {1: rng.randint(2, 20), 2: rng.randint(20, 400), 3: rng.randint(30, 900)}[d]
        if d == 3:
            weeks, m = rng.randint(2, 12), rng.randint(5, 200)
            if rng.random() < 0.5:
                return (f"Today is {WEEKDAYS[start]}. {name}'s exam is {n} days from today, and the results come out {weeks} weeks "
                        f"and {m} days after the exam. On which day of the week do the results come out? Answer with the weekday name.",
                        WEEKDAYS[(start + n + 7 * weeks + m) % 7])
            return (f"Today is {WEEKDAYS[start]}. {name}'s exam is {n} days from today, and the results come out {weeks} weeks after "
                    f"the exam. A review session is held {m} days before the results come out. On which day of the week is the "
                    "review session? Answer with the weekday name.", WEEKDAYS[(start + n + 7 * weeks - m) % 7])
        ago = d == 2 and rng.random() < 0.5
        event = rng.choice(["birthday party", "dentist visit", "piano recital", "job interview", "flight", "match", "deadline"])
        if ago:
            question = f"{name}'s {event} was {n} days ago. On which day of the week was it?"
        else:
            question = f"{name}'s {event} is {n} days from today. On which day of the week is it?"
        return (f"Today is {WEEKDAYS[start]}. {question} Answer with the weekday name.",
                WEEKDAYS[(start - n if ago else start + n) % 7])
    span = 330 if d == 4 else rng.randint(400, 2200)
    a = datetime.date(rng.randint(1990, 2030), 1, 1) + datetime.timedelta(days=rng.randint(0, 364))
    b = a + datetime.timedelta(days=rng.randint(30, span) * rng.choice([1, -1] if d == 5 else [1]))
    tense = "was" if b < a else "will be"
    return (f"{_date_text(a)} is a {a.strftime('%A')}. What day of the week {tense} {_date_text(b)}? "
            "Answer with the weekday name.", b.strftime("%A"))


# ---- boolean -----------------------------------------------------------------------------------

def _bool_expr(rng, depth, ops, variables):
    if depth == 0 or rng.random() < 0.2:
        v = rng.choice(variables)
        return (f"not {v}", lambda e, v=v: not e[v]) if rng.random() < 0.3 else (v, lambda e, v=v: e[v])
    op = rng.choice(ops)
    lt, lf = _bool_expr(rng, depth - 1, ops, variables)
    if op == "not":
        return (f"not {lt}" if " " not in lt else f"not ({lt})"), lambda e: not lf(e)
    rt, rf = _bool_expr(rng, depth - 1, ops, variables)
    fn = {"and": lambda a, b: a and b, "or": lambda a, b: a or b, "xor": lambda a, b: a != b,
          "implies": lambda a, b: (not a) or b, "iff": lambda a, b: a == b}[op]
    return f"({lt} {op} {rt})", lambda e: fn(lf(e), rf(e))


def _boolean(rng, d):
    n_vars, depth, n_expr = {1: (2, 1, 1), 2: (3, 2, 1), 3: (3, 3, 2), 4: (4, 3, 3), 5: (5, 4, 3)}[d]
    ops = ["and", "or", "not"] + (["xor", "implies"] if d >= 3 else []) + (["iff"] if d >= 5 else [])
    variables = rng.sample(list("PQRSTUVW"), n_vars)
    env = {v: rng.random() < 0.5 for v in variables}
    exprs = []
    while len(exprs) < n_expr:
        text, fn = _bool_expr(rng, depth, ops, variables)
        if text.count("(") >= min(depth, 2) and text not in [t for t, _ in exprs]:
            exprs.append((text, fn))
    given = ", ".join(f"{v} = {env[v]}" for v in variables)
    note = " (a implies b is false only when a is true and b is false; a xor b is true when exactly one is true)" if d >= 3 else ""
    if n_expr == 1:
        text, fn = exprs[0]
        return f"Let {given}. Evaluate: {text}{note}. Answer True or False.", str(bool(fn(env)))
    listing = " ".join(f"E{i}: {t}." for i, (t, _) in enumerate(exprs, 1))
    return (f"Let {given}.{note} {listing} Which of the expressions are true? List their labels (e.g. E1, E3) separated by commas, or answer none.",
            [f"E{i}" for i, (_, fn) in enumerate(exprs, 1) if fn(env)])


# ---- matching (TEST) ---------------------------------------------------------------------------

CATEGORIES = {
    "pet": ["cat", "dog", "parrot", "rabbit", "turtle"],
    "drink": ["tea", "coffee", "milk", "juice", "water"],
    "color": ["red", "blue", "green", "yellow", "white"],
}
PHRASE = {"pet": "owns the {}", "drink": "drinks {}", "color": "lives in the {} house"}


def _matching_clue(rng, names, cats, sol, d):
    """A random clue true in `sol` (category -> {name: value})."""
    who = rng.choice(names)
    cat = rng.choice(cats)
    kinds = ["is", "is", "not", "either"] if d <= 2 else ["is", "not", "not", "either", "link", "notlink"]
    kind = rng.choice(kinds if len(cats) > 1 else [k for k in kinds if "link" not in k])
    values = CATEGORIES[cat][: len(names)]
    if kind == "is":
        v = sol[cat][who]
        return f"{who} {PHRASE[cat].format(v)}.", {cat}, lambda s, w=who, c=cat, v=v: s[c][w] == v
    if kind == "not":
        v = rng.choice([x for x in values if x != sol[cat][who]])
        return f"{who} does not {PHRASE[cat].format(v).replace('owns', 'own').replace('drinks', 'drink').replace('lives', 'live')}.", {cat}, \
            lambda s, w=who, c=cat, v=v: s[c][w] != v
    if kind == "either":
        other = rng.choice([x for x in values if x != sol[cat][who]])
        pair = sorted([sol[cat][who], other])
        return (f"{who} {PHRASE[cat].format(pair[0])} or {PHRASE[cat].format(pair[1])}.", {cat},
                lambda s, w=who, c=cat, p=tuple(pair): s[c][w] in p)
    c2 = rng.choice([c for c in cats if c != cat])
    v1 = sol[cat][who]
    v2 = sol[c2][who] if kind == "link" else rng.choice([x for x in CATEGORIES[c2][: len(names)] if x != sol[c2][who]])
    subject = "The person who " + PHRASE[cat].format(v1)
    pred = PHRASE[c2].format(v2)
    if kind == "notlink":
        pred = "does not " + pred.replace("owns", "own").replace("drinks", "drink").replace("lives", "live")

    def check(s, c1=cat, v1=v1, c2=c2, v2=v2, neg=kind == "notlink"):
        owner = next(n for n, v in s[c1].items() if v == v1)
        return (s[c2][owner] != v2) if neg else (s[c2][owner] == v2)

    return f"{subject} {pred}.", {cat, c2}, check


def _solutions(names, cats, clues, limit=2):
    """Enumerate assignments category by category, pruning with clues whose categories are all assigned."""
    found = []

    def extend(i, partial):
        if len(found) >= limit:
            return
        if i == len(cats):
            found.append({c: dict(v) for c, v in partial.items()})
            return
        cat = cats[i]
        assigned = set(cats[: i + 1])
        ready = [f for _, used, f in clues if cat in used and used <= assigned]
        for perm in itertools.permutations(CATEGORIES[cat][: len(names)]):
            partial[cat] = dict(zip(names, perm))
            if all(f(partial) for f in ready):
                extend(i + 1, partial)
        partial.pop(cat, None)

    extend(0, {})
    return found


def _matching(rng, d):
    n, n_cats = {1: (3, 1), 2: (3, 2), 3: (4, 2), 4: (4, 3), 5: (5, 3)}[d]
    names = rng.sample(NAMES, n)
    cats = rng.sample(list(CATEGORIES), n_cats)
    sol = {c: dict(zip(names, rng.sample(CATEGORIES[c][:n], n))) for c in cats}
    clues, count = [], MATCH_CAP
    while count > 1:
        clue = _matching_clue(rng, names, cats, sol, d)
        new_count = len(_solutions(names, cats, clues + [clue], MATCH_CAP))
        if new_count < count or count == MATCH_CAP:
            clues, count = clues + [clue], new_count
    for clue in rng.sample(clues, len(clues)):
        rest = [c for c in clues if c is not clue]
        if len(_solutions(names, cats, rest)) == 1:
            clues = rest
    assert len(_solutions(names, cats, clues)) == 1
    options = "; ".join(f"{c}s: {', '.join(CATEGORIES[c][:n])}" for c in cats)
    stated = {t.split(" ")[0] for t, _, _ in clues if " not " not in t and " or " not in t}
    target = rng.choice([x for x in names if x not in stated] or names)
    task = (f"{', '.join(names)} each have a different value in every category ({options}). "
            + " ".join(t for t, _, _ in clues))
    if n_cats == 1:
        return task + f" What is {target}'s {cats[0]}? Answer with one word.", sol[cats[0]][target]
    return (task + f" Give {target}'s {', '.join(cats)}, in that order, separated by commas.",
            ", ".join(sol[c][target] for c in cats))


# ---- syllogism (TEST) --------------------------------------------------------------------------

TERMS = ["blickets", "daxes", "wugs", "feps", "zorbs", "kivas", "lumps", "toves", "snarks", "gloms", "brens", "quids"]


def _holds_universally(form, a, b, types):
    if form == "all":
        return all(t[b] for t in types if t[a])
    return all(not t[b] for t in types if t[a])  # "no"


def _region(form, a, b, types):
    return [t for t in types if t[a] and (t[b] if form == "some" else not t[b])]


def _entails(premises, conclusion, n_terms):
    """Exact entailment check over all 2^n membership types (empty-domain-free models)."""
    types = [dict(enumerate(bits)) for bits in itertools.product([True, False], repeat=n_terms)]
    allowed = [t for t in types if all(_holds_universally(f, a, b, [t]) for f, a, b in premises if f in ("all", "no"))]
    existentials = [_region(f, a, b, allowed) for f, a, b in premises if f in ("some", "somenot")]
    if any(not r for r in existentials):
        return None  # inconsistent premises
    form, a, b = conclusion
    if form in ("all", "no"):
        return _holds_universally(form, a, b, allowed)
    target = _region(form, a, b, allowed)
    return any(all(t in target for t in region) for region in existentials)


def _statement(form, a, b):
    return {"all": f"All {a} are {b}", "no": f"No {a} are {b}", "some": f"Some {a} are {b}",
            "somenot": f"Some {a} are not {b}"}[form]


def _syllogism(rng, d):
    n_terms, n_prem = {1: (3, 2), 2: (3, 3), 3: (4, 3), 4: (5, 4), 5: (6, 5)}[d]
    terms = rng.sample(TERMS, n_terms)
    want = rng.random() < 0.5
    forms = ["all", "all", "no", "some", "somenot"] + (["all", "no"] if d >= 3 else [])
    for _ in range(MAX_TRIES * 4):
        chain = list(range(n_terms))
        rng.shuffle(chain)
        premises = []
        for i in range(n_prem):  # mostly a chain so conclusions need several hops
            a, b = (chain[i], chain[i + 1]) if i < n_terms - 1 else tuple(rng.sample(range(n_terms), 2))
            premises.append((rng.choice(forms), a, b))
        if d >= 3:  # conclusion links terms at least two hops apart on the chain
            i, j = sorted(rng.sample(range(n_terms), 2))
            if j - i < 2:
                continue
            pair = [chain[i], chain[j]]
            rng.shuffle(pair)
        else:
            pair = rng.sample(range(n_terms), 2)
        conclusion = (rng.choice(forms), *pair)
        if conclusion in premises:
            continue
        verdict = _entails(premises, conclusion, n_terms)
        if verdict is not None and verdict == want:
            break
    else:
        raise RuntimeError("no syllogism found")
    rng.shuffle(premises)
    text = " ".join(_statement(f, terms[a], terms[b]) + "." for f, a, b in premises)
    concl = _statement(conclusion[0], terms[conclusion[1]], terms[conclusion[2]])
    return (f"Assume these statements are true: {text} Does it necessarily follow that {concl[0].lower() + concl[1:]}? "
            "(\"Some\" means at least one; \"All\" and \"No\" statements do not imply that anything of that kind exists.) "
            "Answer yes or no.", "yes" if want else "no")


# ---- calendar (FRESH) --------------------------------------------------------------------------

def _calendar(rng, d):
    year = rng.randint(1995, 2035)
    if d <= 4:
        if d == 1:
            a = datetime.date(year, rng.randint(1, 12), rng.randint(1, 10))
            b = a + datetime.timedelta(days=rng.randint(3, 18))
        elif d == 2:
            a = datetime.date(year, rng.randint(1, 9), rng.randint(1, 28))
            b = a + datetime.timedelta(days=rng.randint(20, 120))
        elif d == 3:
            leap = rng.choice([y for y in range(1996, 2036, 4)])
            a = datetime.date(leap, 1, rng.randint(1, 31))
            b = datetime.date(leap, rng.randint(3, 6), rng.randint(1, 28))
        else:
            a = datetime.date(year, rng.randint(1, 12), rng.randint(1, 28))
            b = a + datetime.timedelta(days=rng.randint(400, 1500))
        return (f"How many days after {_date_text(a)} is {_date_text(b)}? Answer with a whole number.", str((b - a).days))
    a = datetime.date(year, rng.randint(1, 12), rng.randint(1, 28))
    b = a + datetime.timedelta(days=rng.randint(40, 200))
    target = rng.randrange(7)
    count = sum((a + datetime.timedelta(days=i)).weekday() == target for i in range((b - a).days + 1))
    return (f"{_date_text(a)} is a {a.strftime('%A')}. How many {WEEKDAYS[target]}s are there from {_date_text(a)} to "
            f"{_date_text(b)}, both dates included? Answer with a whole number.", str(count))


BUILDERS = {
    "logic.ordering": _ordering, "logic.knights": _knights, "logic.weekday": _weekday, "logic.boolean": _boolean,
    "logic.matching": _matching, "logic.syllogism": _syllogism, "logic.calendar": _calendar,
}


def generate(family: str, difficulty: int, seed: int) -> dict:
    task, gold = BUILDERS[family](rng_for(family, difficulty, seed), difficulty)
    return {"task": task, "gold": gold}
