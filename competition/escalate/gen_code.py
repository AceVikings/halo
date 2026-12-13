"""Small Python function tasks with a docstring spec, a reference solution and 8 hidden tests.

`generate(family, difficulty, seed)` returns {"task": str, "gold": {"entry_point", "tests", "reference"}}.
Difficulty sets the number of spec constraints and of edge-case tests. Expected outputs come from
the generator's own reference source (trusted, generator-authored); model code only ever runs in
the checker's subprocess.
"""

import json
import string
from dataclasses import dataclass, field

from families import rng_for

N_TESTS = 8
MAX_TRIES = 200
N_EDGE = {1: 1, 2: 2, 3: 2, 4: 3, 5: 4}


@dataclass
class CodeTask:
    name: str
    params: str
    doc: list[str]
    body: list[str]
    edge_inputs: list[tuple]
    random_input: object  # callable(rng) -> tuple of args
    helpers: list[str] = field(default_factory=list)


def _source(task: CodeTask, with_body: bool = True) -> str:
    doc = "\n".join(("    " + line) if line else "" for line in task.doc)
    lines = [f"def {task.name}({task.params}):", f'    """{doc.lstrip()}', '    """']
    if with_body:
        lines += ["    " + h for h in task.helpers] + ["    " + b for b in task.body]
    return "\n".join(lines) + "\n"


def to_json_value(x):
    return json.loads(json.dumps(x))


# ---- TRAIN: string pipelines -------------------------------------------------------------------

def _string_ops(rng):
    chars = "".join(rng.sample("aeiourstln", 3))
    k = rng.randint(2, 4)
    a, b = rng.sample("aeiost", 2)
    sep = rng.choice(["-", "_", "+"])
    return [
        ("Convert all letters to lowercase.", "s = s.lower()"),
        ("Swap the case of every letter.", "s = s.swapcase()"),
        ("Reverse the string.", "s = s[::-1]"),
        (f"Remove every character that appears in {chars!r}.", f"s = ''.join(c for c in s if c not in {chars!r})"),
        ("Collapse every run of identical consecutive characters into one (e.g. 'aab' -> 'ab'; case-sensitive).",
         "s = ''.join(c for i, c in enumerate(s) if i == 0 or c != s[i - 1])"),
        (f"Rotate the string left by {k} positions (amount taken modulo the length; '' stays '').",
         f"s = s[{k} % len(s):] + s[:{k} % len(s)] if s else s"),
        (f"Replace every digit d with the digit (d + {k}) mod 10.",
         f"s = ''.join(str((int(c) + {k}) % 10) if c.isdigit() else c for c in s)"),
        (f"Keep only the characters at indices 0, {k}, {2 * k}, ... (every {k}-th character).", f"s = s[::{k}]"),
        (f"Replace every {a!r} (lowercase only) with {b!r}.", f"s = s.replace({a!r}, {b!r})"),
        (f"Strip leading/trailing spaces and replace each run of spaces with a single {sep!r}.",
         f"s = {sep!r}.join(w for w in s.split(' ') if w)"),
        ("Remove all digits.", "s = ''.join(c for c in s if not c.isdigit())"),
        ("Replace every vowel (a, e, i, o, u in either case) with '*'.", "s = ''.join('*' if c in 'aeiouAEIOU' else c for c in s)"),
    ]


def _random_text(rng, max_len=14):
    alphabet = string.ascii_letters[:12] + "aeiouAE" + "0123456789"[: rng.randint(2, 10)] + "  "
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(1, max_len)))


def _strings(rng, d):
    ops = rng.sample(_string_ops(rng), {1: 1, 2: 2, 3: 3, 4: 4, 5: rng.randint(5, 6)}[d])
    name = rng.choice(["transform", "clean_text", "rewrite", "scramble", "encode_text", "mangle", "reshape_text", "process"])
    doc = ["Apply these steps to s, in order, and return the result:"]
    doc += [f"{i}. {op_doc}" for i, (op_doc, _) in enumerate(ops, 1)]
    body = [code for _, code in ops] + ["return s"]
    edges = [("",), ("  aA  bB  ",), ("x",), ("1122 33aa",), ("AEIOU aeiou",)]
    return CodeTask(name, "s: str", doc, body, edges, lambda r: (_random_text(r),))


# ---- TRAIN: integer-list pipelines -------------------------------------------------------------

def _list_ops(rng):
    k = rng.randint(2, 5)
    t = rng.randint(-3, 6)
    return [
        ("Remove duplicates, keeping the first occurrence of each value.", "xs = list(dict.fromkeys(xs))"),
        (f"Keep only values strictly greater than {t}.", f"xs = [x for x in xs if x > {t}]"),
        ("Keep only even values.", "xs = [x for x in xs if x % 2 == 0]"),
        ("Sort in descending order.", "xs = sorted(xs, reverse=True)"),
        ("Sort in ascending order.", "xs = sorted(xs)"),
        (f"Multiply every value by {k}.", f"xs = [x * {k} for x in xs]"),
        ("Replace the list by its running (prefix) sums.", "xs = [sum(xs[:i + 1]) for i in range(len(xs))]"),
        ("Reverse the list.", "xs = xs[::-1]"),
        (f"Keep only the first {k} elements (all of them if there are fewer).", f"xs = xs[:{k}]"),
        ("Replace the list by the differences xs[i+1] - xs[i] of neighbours (fewer than 2 elements gives []).",
         "xs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]"),
        ("Remove the elements at odd indices (keep indices 0, 2, 4, ...).", "xs = xs[::2]"),
        (f"Replace each value v by v % {k} (Python's %, so the result is never negative).", f"xs = [x % {k} for x in xs]"),
    ]


LIST_FINISHERS = [
    ("Return the resulting list.", "return xs"),
    ("Return the sum of the resulting list (0 if it is empty).", "return sum(xs)"),
    ("Return the largest value of the resulting list, or None if it is empty.", "return max(xs) if xs else None"),
    ("Return the number of elements in the resulting list.", "return len(xs)"),
]


def _lists(rng, d):
    ops = rng.sample(_list_ops(rng), {1: 1, 2: 2, 3: 3, 4: 4, 5: rng.randint(5, 6)}[d])
    finish = LIST_FINISHERS[0] if d <= 2 else rng.choice(LIST_FINISHERS)
    name = rng.choice(["crunch", "pipeline", "reduce_list", "process_numbers", "squash", "transform_list", "churn"])
    doc = ["Apply these steps to the list xs (do not modify the input list), in order:"]
    doc += [f"{i}. {op_doc}" for i, (op_doc, _) in enumerate(ops, 1)] + [finish[0]]
    low = 0 if d <= 2 else -15

    def rand(r):
        return ([r.randint(low, 15) for _ in range(r.randint(1, 9))],)

    edges = [([],), ([7],), ([4, 4, 4, 4],), ([-3, 0, -3, 5],), ([2, -1],)]
    return CodeTask(name, "xs: list[int]", doc, [c for _, c in ops] + [finish[1]], edges, rand)


# ---- TRAIN: dict / counting --------------------------------------------------------------------

VOCAB = ["apple", "Apple", "the", "The", "cat", "dog", "a", "an", "of", "sun", "Sun", "go", "tree", "it"]


def _random_sentence(rng):
    words = [rng.choice(VOCAB) + rng.choice(["", "", "", ",", ".", "!", "?"]) for _ in range(rng.randint(1, 10))]
    return " ".join(words)


def _counting(rng, d):
    if rng.random() < 0.6:
        n_opts = d - 1
        opts = rng.sample(["lower", "strip", "minlen", "mincount", "stop"], n_opts)
        k, m = rng.randint(2, 3), rng.randint(2, 3)
        stop = sorted(rng.sample(["the", "a", "an", "of", "it"], 2))
        doc = ["Split text on whitespace into words. Return a dict mapping each word to how many times it occurs."]
        body = ["counts = {}", "for w in text.split():"]
        steps = []
        for opt in ["lower", "strip", "minlen", "stop"]:
            if opt not in opts:
                continue
            if opt == "lower":
                steps.append("lowercase the word")
                body.append("    w = w.lower()")
            elif opt == "strip":
                steps.append("strip the characters . , ! ? from both ends and skip the word if nothing is left")
                body += ["    w = w.strip('.,!?')", "    if not w:", "        continue"]
            elif opt == "minlen":
                steps.append(f"skip the word if it is shorter than {k} characters")
                body += [f"    if len(w) < {k}:", "        continue"]
            else:
                steps.append(f"skip the word if it is one of {stop}")
                body += [f"    if w in {stop}:", "        continue"]
        body.append("    counts[w] = counts.get(w, 0) + 1")
        if steps:
            doc.append("Process each word with these steps, in order: " + "; ".join(steps) + ".")
        if "mincount" in opts:
            doc.append(f"Only include words that occur at least {m} times.")
            body.append(f"return {{w: c for w, c in counts.items() if c >= {m}}}")
        else:
            body.append("return counts")
        name = rng.choice(["word_counts", "tally_words", "count_words", "word_histogram"])
        edges = [("",), ("The the THE the.",), ("a, a. a! of",), ("   ",)]
        return CodeTask(name, "text: str", doc, body, edges, lambda r: (_random_sentence(r),))
    ci = d >= 2 and rng.random() < 0.7
    alpha = rng.random() < 0.5
    tie = "alphabetical order" if alpha else "the position of their first appearance (after the preprocessing)"
    doc = ["Return a list of the k most frequent characters of s, most frequent first.",
           "Spaces are ignored" + (" and letters are compared case-insensitively (report them lowercase)." if ci else ".")]
    if d >= 2:
        doc.append(f"Ties are broken by {tie}.")
    else:
        doc.append(f"Ties are broken by {tie}. If there are fewer than k distinct characters, return all of them.")
    if d >= 3:
        doc.append("If there are fewer than k distinct characters, return all of them; k == 0 gives [].")
    body = ["t = s.replace(' ', '')"] + (["t = t.lower()"] if ci else []) + [
        "counts = {}", "for ch in t:", "    counts[ch] = counts.get(ch, 0) + 1",
        "order = sorted(counts, key=lambda ch: (-counts[ch], ch))" if alpha
        else "order = sorted(counts, key=lambda ch: (-counts[ch], t.index(ch)))",
        "return order[:k]",
    ]
    name = rng.choice(["top_chars", "most_common_chars", "frequent_letters", "char_leaders"])
    edges = [("", 2), ("aAbB ab", 3), ("zzyyx", 0), ("q", 5)]
    return CodeTask(name, "s: str, k: int", doc, body, edges, lambda r: (_random_text(r, 16), r.randint(1, 4)))


# ---- TRAIN: number theory over a range ---------------------------------------------------------

IS_PRIME = ["def is_prime(n):", "    if n < 2:", "        return False",
            "    return all(n % p for p in range(2, int(n ** 0.5) + 1))"]


def _conditions(rng):
    a, b = rng.sample([2, 3, 4, 5, 6, 7], 2)
    m = rng.randint(3, 7)
    r = rng.randint(0, m - 1)
    last = rng.randint(0, 9)
    return [
        (f"x is divisible by {a}", f"x % {a} == 0"),
        (f"x is not divisible by {b}", f"x % {b} != 0"),
        ("x is prime (an integer greater than 1 with no divisors other than 1 and itself)", "is_prime(x)"),
        ("the sum of the decimal digits of abs(x) is even", "sum(int(c) for c in str(abs(x))) % 2 == 0"),
        ("x is a palindrome in decimal (negative numbers never are)", "x >= 0 and str(x) == str(x)[::-1]"),
        (f"x % {m} == {r} using Python's % operator (which is never negative here)", f"x % {m} == {r}"),
        ("x is a perfect square (0 counts; negative numbers never are)", "x >= 0 and int(x ** 0.5) ** 2 == x"),
        (f"the last decimal digit of abs(x) is {last}", f"abs(x) % 10 == {last}"),
    ]


NT_AGGREGATES = [
    ("how many there are", "return len(found)"),
    ("their sum (0 if there are none)", "return sum(found)"),
    ("them as a list in increasing order", "return found"),
    ("the largest of them, or None if there are none", "return max(found) if found else None"),
]


def _numtheory(rng, d):
    conds = rng.sample(_conditions(rng), {1: 1, 2: 2, 3: 2, 4: 3, 5: 4}[d])
    agg = NT_AGGREGATES[0] if d == 1 else rng.choice(NT_AGGREGATES)
    doc = ["Consider the integers x with lo <= x <= hi such that:"]
    doc += [f"- {c}" for c, _ in conds]
    doc.append(f"Return {agg[0]}. " + ("If lo > hi the range is empty." if d >= 2 else "You may assume 1 <= lo <= hi."))
    helpers = IS_PRIME if any("is_prime" in e for _, e in conds) else []
    body = ["found = [x for x in range(lo, hi + 1) if " + " and ".join(f"({e})" for _, e in conds) + "]", agg[1]]
    name = rng.choice(["select_numbers", "range_filter", "special_numbers", "scan_range", "count_matches"])

    def rand(r):
        lo = r.randint(1, 60) if d <= 2 else r.randint(-60, 80)
        return (lo, lo + r.randint(0, 40 * d))

    edges = [(1, 1), (10, 3), (-5, 5), (0, 2), (121, 121)] if d >= 2 else [(1, 1)]
    return CodeTask(name, "lo: int, hi: int", doc, body, edges, rand, helpers)


# ---- TEST: intervals ---------------------------------------------------------------------------

def _intervals(rng, d):
    variant = rng.choice(["merge", "length", "overlap"])
    reversed_rule = rng.choice(["swap", "skip"]) if d >= 3 else None
    gap = rng.randint(1, 3) if d >= 4 and variant != "overlap" else 0
    touch = True if d == 1 else rng.random() < 0.5
    doc = ["intervals is a list of [start, end] integer pairs" + (", sorted by start." if d == 1 else " in any order.")]
    prep = ["items = []", "for a, b in intervals:"]
    if reversed_rule == "swap":
        doc.append("An interval with start > end is treated as [end, start].")
        prep += ["    if a > b:", "        a, b = b, a"]
    elif reversed_rule == "skip":
        doc.append("An interval with start > end is invalid and must be ignored.")
        prep += ["    if a > b:", "        continue"]
    else:
        doc.append("Every interval has start <= end.")
    prep += ["    items.append([a, b])", "items.sort()"]
    if variant == "overlap":
        closed = touch
        doc.insert(0, "Return the largest number of intervals that share a common point (0 for no intervals).")
        doc.append("Intervals are closed: [1, 3] and [3, 5] share the point 3." if closed
                   else "Intervals are half-open [start, end): [1, 3] and [3, 5] share no point, and [2, 2] contains nothing.")
        test = "a <= p <= b" if closed else "a <= p < b"
        body = prep + [f"return max((sum(1 for a, b in items if {test}) for p, _ in items), default=0)"]
        name = rng.choice(["max_overlap", "peak_concurrency", "max_simultaneous"])
    else:
        if gap:
            doc.append(f"Two intervals are merged when they overlap, touch, or the gap between them is at most {gap} (e.g. [1, 2] and [{2 + gap}, 9]).")
            cond = f"a <= merged[-1][1] + {gap}"
        elif touch:
            doc.append("Intervals that overlap or touch ([1, 3] and [3, 5]) are merged.")
            cond = "a <= merged[-1][1]"
        else:
            doc.append("Intervals are merged only if they overlap by a positive length: [1, 3] and [3, 5] stay separate, [1, 3] and [2, 5] merge.")
            cond = "a < merged[-1][1]"
        body = prep + ["merged = []", "for a, b in items:", f"    if merged and {cond}:",
                       "        merged[-1][1] = max(merged[-1][1], b)", "    else:", "        merged.append([a, b])"]
        if variant == "merge":
            doc.insert(0, "Merge the intervals and return the merged list of [start, end] pairs sorted by start.")
            body.append("return merged")
            name = rng.choice(["merge_intervals", "union_intervals", "coalesce"])
        else:
            doc.insert(0, "Merge the intervals and return the total length (sum of end - start) of the merged intervals.")
            body.append("return sum(b - a for a, b in merged)")
            name = rng.choice(["covered_length", "total_coverage", "union_length"])

    def rand(r):
        out = []
        for _ in range(r.randint(1, 6)):
            a = r.randint(0, 20)
            b = a + r.randint(0, 6)
            if reversed_rule and r.random() < 0.25:
                a, b = b, a
            out.append([a, b])
        if d == 1:
            out.sort()
        return (out,)

    edges = [([],), ([[1, 3], [3, 5]],), ([[4, 4]],), ([[5, 1], [2, 3]] if reversed_rule else [[2, 6], [1, 9]],), ([[1, 2], [3, 4], [6, 8]],)]
    return CodeTask(name, "intervals: list[list[int]]", doc, body, edges, rand)


# ---- TEST: parsing -----------------------------------------------------------------------------

def _parse_kv(rng, d):
    ps, ks = rng.choice([";", ",", "&", "|"]), rng.choice(["=", ":"])
    dup = rng.choice(["last", "first", "sum"]) if d >= 2 else "last"
    lower = d >= 4 and rng.random() < 0.6
    doc = [f"text holds pairs separated by {ps!r}; each pair is key{ks}value with an integer value (an optional '-' then digits).",
           "Return a dict mapping key to int value."]
    body = ["result = {}", f"for part in text.split({ps!r}):", f"    if {ks!r} not in part:", "        continue",
            f"    key, _, value = part.partition({ks!r})", "    key, value = key.strip(), value.strip()"]
    if d >= 2:
        doc.append("Ignore spaces around keys and values.")
    if d >= 3:
        doc.append(f"Skip segments without {ks!r}, with an empty key, or whose value is not an integer; split at the first {ks!r}.")
    if lower:
        doc.append("Keys are case-insensitive: store them lowercase.")
        body.append("    key = key.lower()")
    body += ["    digits = value[1:] if value.startswith('-') else value",
             "    if not key or not digits.isdigit():", "        continue", "    n = int(value)"]
    doc.append({"last": "If a key repeats, the last value wins.", "first": "If a key repeats, the first value wins.",
                "sum": "If a key repeats, add its values together."}[dup])
    body += {"last": ["    result[key] = n"], "first": ["    if key not in result:", "        result[key] = n"],
             "sum": ["    result[key] = result.get(key, 0) + n"]}[dup]
    body.append("return result")
    keys = ["a", "b", "x", "id", "Age", "AGE", "n"]

    def rand(r):
        parts = []
        for _ in range(r.randint(1, 5)):
            k, v = r.choice(keys if lower else keys[:5]), str(r.randint(-20, 99))
            if d >= 2 and r.random() < 0.3:
                k, v = f" {k} ", f"{v} "
            if d >= 3 and r.random() < 0.2:
                v = r.choice(["x1", "", "4.5", "--2"])
            parts.append(f"{k}{ks}{v}")
        if d >= 3 and r.random() < 0.3:
            parts.append(r.choice(["", "junk", f"{ks}5"]))
        return (ps.join(parts),)

    edges = [("",), (f"a{ks}1{ps}a{ks}2",), (f"x{ks}-3{ps}{ps}y{ks}{ks}4",), (f" Id {ks} 7 {ps}id{ks}8",)]
    if d < 3:
        edges = [("",), (f"a{ks}1{ps}a{ks}2",), (f"x{ks}-3{ps}y{ks}4",)]
    name = rng.choice(["parse_pairs", "parse_settings", "read_config", "decode_fields"])
    return CodeTask(name, "text: str", doc, body, edges, rand)


def _parse_duration(rng, d):
    units = {"h": 3600, "m": 60, "s": 1}
    if d >= 3:
        units = {"d": 86400, **units}
    ci = d >= 4
    doc = ["text is a duration made of components like '2h', '15m', '30s'" + (", '1d' (days)" if "d" in units else "") + ".",
           "Return the total number of seconds. Components may appear in any order, may repeat (they add up) and may be separated by spaces."]
    if ci:
        doc.append("Unit letters may be upper or lower case.")
    if d >= 2:
        doc.append("An empty or all-space string gives 0.")
    if d >= 3:
        doc.append("Return -1 if the text is malformed: any other character, a unit with no number before it, a space inside a number or between a number and its unit, or a number with no unit.")
    else:
        doc.append("The input is always well formed.")
    body = [f"units = {units!r}", "total, num = 0, ''", "for ch in text.lower():" if ci else "for ch in text:",
            "    if ch.isdigit():", "        num += ch", "    elif ch in units:", "        if not num:", "            return -1",
            "        total += int(num) * units[ch]", "        num = ''", "    elif ch == ' ' and not num:", "        continue",
            "    else:", "        return -1", "return -1 if num else total"]

    def rand(r):
        parts = []
        for u in r.sample(list(units), r.randint(1, len(units))):
            parts.append(f"{r.randint(1, 59)}{u.upper() if ci and r.random() < 0.4 else u}")
        text = (" " if r.random() < 0.5 else "").join(parts)
        if d >= 3 and r.random() < 0.3:
            text = r.choice([text + "5", "x" + text, text.replace(parts[0][-1], " " + parts[0][-1], 1), "m" + text])
        return (text,)

    edges = [("",), ("1h1h",), ("90s 2m",), ("5 m",), ("h",)] if d >= 3 else [("",), ("1h1h",), ("90s 2m",)]
    name = rng.choice(["to_seconds", "parse_duration", "duration_seconds"])
    return CodeTask(name, "text: str", doc, body, edges, rand)


def _random_expr(r, depth, ops, parens, unary):
    if depth == 0 or r.random() < 0.3:
        n = str(r.randint(0, 20))
        return ("-" + n) if unary and r.random() < 0.15 else n
    left = _random_expr(r, depth - 1, ops, parens, unary)
    right = _random_expr(r, depth - 1, ops, parens, unary)
    if right.startswith("-"):
        right = right[1:]
    e = f"{left}{r.choice(['', ' '])}{r.choice(ops)}{r.choice(['', ' '])}{right}"
    return f"({e})" if parens and r.random() < 0.4 else e


def _parse_expr(rng, d):
    ops = "+-" if d <= 2 else "+-*"
    parens, unary = d >= 4, d >= 5
    doc = [f"expr is an integer arithmetic expression using non-negative integers and the operators {', '.join(ops)}" +
           (", parentheses" if parens else "") + ", with arbitrary spaces.", "Return its integer value."]
    doc.append("'*' binds tighter than '+' and '-'; operators of equal precedence go left to right." if "*" in ops
               else "Evaluate left to right.")
    if unary:
        doc.append("A '-' at the start of the expression or right after '(' is a unary minus.")
    doc.append("Do not use eval or exec.")
    body = [
        "tokens, num = [], ''",
        "for ch in expr + ' ':",
        "    if ch.isdigit():",
        "        num += ch",
        "        continue",
        "    if num:",
        "        tokens.append(int(num))",
        "        num = ''",
        "    if ch in '+-*()':",
        "        tokens.append(ch)",
        "pos = 0",
        "def atom():",
        "    nonlocal pos",
        "    tok = tokens[pos]",
        "    pos += 1",
        "    if tok == '-':",
        "        return -atom()",
        "    if tok == '(':",
        "        value = total()",
        "        pos += 1",
        "        return value",
        "    return tok",
        "def product():",
        "    nonlocal pos",
        "    value = atom()",
        "    while pos < len(tokens) and tokens[pos] == '*':",
        "        pos += 1",
        "        value *= atom()",
        "    return value",
        "def total():",
        "    nonlocal pos",
        "    value = product()",
        "    while pos < len(tokens) and tokens[pos] in '+-':",
        "        op = tokens[pos]",
        "        pos += 1",
        "        value = value + product() if op == '+' else value - product()",
        "    return value",
        "return total()",
    ]
    depth = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3}[d]
    edges = [("7",), ("2 - 3 - 4",), ("2+3*4" if "*" in ops else "10-2+3",), ("(1+2)*(3-5)" if parens else "0 + 0",), ("-(2*3)+-4" if unary else "12",)]
    name = rng.choice(["evaluate", "calc", "eval_expression", "compute"])
    return CodeTask(name, "expr: str", doc, body, edges, lambda r: (_random_expr(r, depth + 1, ops, parens, unary),))


def _parsing(rng, d):
    return rng.choice([_parse_kv, _parse_duration, _parse_expr])(rng, d)


# ---- FRESH: matrices ---------------------------------------------------------------------------

def _random_grid(r, binary):
    rows, cols = r.randint(1, 5), r.randint(1, 5)
    return [[r.randint(0, 1) if binary else r.randint(0, 9) for _ in range(cols)] for _ in range(rows)]


def _matrix(rng, d):
    variant = rng.choice(["spiral", "islands", "peaks"])
    diag = d >= 3 and rng.random() < 0.5
    nbrs = "[(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]" if diag else "[(-1, 0), (1, 0), (0, -1), (0, 1)]"
    adj = "8 neighbours (diagonals count)" if diag else "4 neighbours (up, down, left, right)"
    if variant == "spiral":
        ccw = d >= 3 and rng.random() < 0.5
        doc = ["grid is a rectangular list of rows. Return its elements in spiral order starting at the top-left corner, going "
               + ("down first (counter-clockwise)." if ccw else "right first (clockwise)."),
               "An empty grid ([] or [[]]) gives []." if d >= 2 else "The grid is non-empty."]
        body = (["m = [list(r) for r in zip(*grid)]"] if ccw else ["m = [list(r) for r in grid]"]) + [
            "out = []", "while m and m[0]:", "    out += m.pop(0)", "    m = [list(r) for r in zip(*m)][::-1]", "return out"]
        edges = [([[1]],), ([[1, 2, 3]],), ([[1], [2], [3]],), ([],), ([[]],)] if d >= 2 else [([[1]],)]
        name = rng.choice(["spiral_order", "spiral", "unroll_spiral"])
        return CodeTask(name, "grid: list[list[int]]", doc, body, edges, lambda r: (_random_grid(r, False),))
    if variant == "islands":
        min_size = rng.randint(2, 3) if d >= 4 else 1
        doc = ["grid is a rectangular list of rows of 0/1. An island is a maximal group of 1-cells connected through " + adj + ".",
               "Return the number of islands" + (f" with at least {min_size} cells." if min_size > 1 else "."),
               "An empty grid gives 0."]
        body = ["seen, count = set(), 0", "for i, row in enumerate(grid):", "    for j, v in enumerate(row):",
                "        if v != 1 or (i, j) in seen:", "            continue", "        stack, size = [(i, j)], 0", "        seen.add((i, j))",
                "        while stack:", "            y, x = stack.pop()", "            size += 1", f"            for dy, dx in {nbrs}:",
                "                ny, nx = y + dy, x + dx",
                "                if 0 <= ny < len(grid) and 0 <= nx < len(grid[ny]) and grid[ny][nx] == 1 and (ny, nx) not in seen:",
                "                    seen.add((ny, nx))", "                    stack.append((ny, nx))",
                f"        if size >= {min_size}:", "            count += 1", "return count"]
        edges = [([],), ([[1, 0], [0, 1]],), ([[1, 1, 1]],), ([[0]],), ([[1, 0, 1], [0, 1, 0], [1, 0, 1]],)]
        name = rng.choice(["count_islands", "islands", "num_islands"])
        return CodeTask(name, "grid: list[list[int]]", doc, body, edges, lambda r: (_random_grid(r, True),))
    doc = ["grid is a rectangular list of rows of integers. A peak is a cell strictly greater than each of its existing "
           + adj + "; cells on the border just have fewer neighbours.", "Return the number of peaks. An empty grid gives 0; a 1x1 grid has one peak."]
    body = ["count = 0", "for i, row in enumerate(grid):", "    for j, v in enumerate(row):", "        ok = True",
            f"        for dy, dx in {nbrs}:", "            y, x = i + dy, j + dx",
            "            if 0 <= y < len(grid) and 0 <= x < len(grid[y]) and grid[y][x] >= v:", "                ok = False",
            "        count += ok", "return count"]
    edges = [([],), ([[5]],), ([[3, 3], [3, 3]],), ([[1, 2, 1]],), ([[1, 0, 1], [0, 0, 0], [1, 0, 1]],)]
    name = rng.choice(["count_peaks", "peaks", "local_maxima"])
    return CodeTask(name, "grid: list[list[int]]", doc, body, edges, lambda r: (_random_grid(r, False),))


BUILDERS = {
    "code.strings": _strings, "code.lists": _lists, "code.counting": _counting, "code.numtheory": _numtheory,
    "code.intervals": _intervals, "code.parsing": _parsing, "code.matrix": _matrix,
}


def _run_reference(source: str, name: str, args: tuple):
    namespace: dict = {}
    exec(compile(source, f"<reference {name}>", "exec"), namespace)  # trusted, generator-authored source
    return namespace[name](*json.loads(json.dumps(list(args))))


def _is_informative(tests: list) -> bool:
    """Reject test sets a constant function would mostly pass (e.g. every output is None or {})."""
    outputs = [json.dumps(expected, sort_keys=True) for _, expected in tests]
    return len(set(outputs)) >= 3 and max(outputs.count(o) for o in outputs) <= 4


def generate(family: str, difficulty: int, seed: int) -> dict:
    rng = rng_for(family, difficulty, seed)
    for _ in range(MAX_TRIES):
        result = _attempt(rng, family, difficulty)
        if _is_informative(result["gold"]["tests"]):
            return result
    raise RuntimeError(f"{family} d={difficulty} seed={seed}: no informative test set in {MAX_TRIES} tries")


def _attempt(rng, family: str, difficulty: int) -> dict:
    task = BUILDERS[family](rng, difficulty)
    source = _source(task)
    inputs = [list(a) for a in task.edge_inputs[: N_EDGE[difficulty]]]
    seen = {json.dumps(a) for a in inputs}
    example = None
    for _ in range(1000):
        if len(inputs) >= N_TESTS and example is not None:
            break
        args = to_json_value(list(task.random_input(rng)))
        key = json.dumps(args)
        if key in seen:
            continue
        seen.add(key)
        if example is None:
            example = args
        else:
            inputs.append(args)
    tests = [[args, to_json_value(_run_reference(source, task.name, args))] for args in inputs]
    example_out = _run_reference(source, task.name, example)
    call = f"{task.name}({', '.join(repr(a) for a in example)})"
    text = ("Implement this Python function (standard library only):\n\n" + _source(task, with_body=False)
            + f"\nExample: {call} returns {example_out!r}")
    return {"task": text, "gold": {"entry_point": task.name, "tests": tests, "reference": source}}
