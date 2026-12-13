"""Templated multi-step math word problems with exact answers (Fraction arithmetic).

`generate(family, difficulty, seed)` returns {"task": str, "gold": int|float}. Difficulty sets the
number of reasoning steps (1 -> 1-2, 5 -> 5-7), operand size and distractor sentences.
"""

import itertools
import math
from fractions import Fraction

from families import NAMES, rng_for

STEPS = {1: (1, 2), 2: (2, 3), 3: (3, 4), 4: (4, 5), 5: (5, 7)}
DISTRACTORS = {1: (0, 0), 2: (0, 1), 3: (1, 1), 4: (1, 2), 5: (2, 3)}
MAX_TRIES = 2000

DISTRACTOR_TEMPLATES = [
    "{name} has lived in the same town for {n} years.",
    "The building next door has {n} floors.",
    "{name}'s cousin is {n} years old.",
    "Last month it rained on {n} days.",
    "{name} owns {n} houseplants.",
    "The nearest bus stop is {n} meters away.",
    "{name} read {n} pages of a novel that morning.",
    "A poster on the wall lists {n} upcoming events.",
]


def fmt(x: Fraction) -> str:
    """Exact decimal rendering of a Fraction whose denominator divides a power of ten."""
    if x.denominator == 1:
        return str(x.numerator)
    s = f"{float(x):.6f}".rstrip("0").rstrip(".")
    return s


def _is_nice(x: Fraction, limit: int = 10**9) -> bool:
    return 0 < x < limit and (x * 100).denominator == 1


def _gold(x: Fraction) -> int | float:
    return x.numerator if x.denominator == 1 else float(x)


def _pct(rng, choices=(5, 10, 15, 20, 25, 30, 40, 50)) -> int:
    return rng.choice(choices)


# ---- TRAIN families ---------------------------------------------------------------------------

def _percent(rng, steps, scale):
    item = rng.choice(["jacket", "bicycle", "lamp", "printer", "tent", "guitar", "sofa", "camera", "drone"])
    name = rng.choice(NAMES)
    price = Fraction(rng.randint(2, 10 + 30 * scale) * rng.choice([5, 10, 20]))
    total, bought = price, False
    ask_percent = steps >= 5 and rng.random() < 0.5
    sents = [f"A store lists a {item} at ${fmt(price)}."]
    for _ in range(steps - (1 if ask_percent else 0)):
        op = rng.choice(["up", "down", "down", "tax", "qty", "coupon"])
        what = "the bill" if bought else "the price"
        if op == "up":
            p = _pct(rng)
            sents.append(f"Then {what} is raised by {p}%.")
            total *= 1 + Fraction(p, 100)
        elif op == "down":
            p = _pct(rng)
            sents.append(f"Then {what} is reduced by {p}%.")
            total *= 1 - Fraction(p, 100)
        elif op == "tax":
            p = rng.choice([4, 5, 6, 8, 10, 12])
            sents.append(f"Then a {p}% sales tax is added to {what}.")
            total *= 1 + Fraction(p, 100)
        elif op == "qty" and not bought:
            q = rng.randint(2, 3 + scale)
            sents.append(f"{name} buys {q} {item}s at the current price.")
            total *= q
            bought = True
        else:
            c = rng.choice([5, 10, 15, 20, 25]) * scale
            if c >= total:
                continue
            sents.append(f"Then a ${c} coupon is applied to {what}.")
            total -= c
    if ask_percent:
        return sents, "The final amount is what percent of the original list price of one item?", total / price * 100
    return sents, f"How many dollars does {name} pay in the end?" if bought else "What is the final price in dollars?", total


def _rates(rng, steps, scale):
    name = rng.choice(NAMES)
    vehicle, unit = rng.choice([("drives", 10), ("cycles", 2), ("rides a scooter", 3)])
    ask_avg = steps >= 3
    n_legs = max(1, steps - 1) if ask_avg else steps
    kinds = [rng.choice("TD") for _ in range(n_legs)]
    if not ask_avg:
        kinds = [kinds[0]] * n_legs
    dist, time, sents = Fraction(0), Fraction(0), []
    for i, kind in enumerate(kinds):
        v = Fraction(unit * rng.randint(2, 4 + 2 * scale))
        lead = "First" if i == 0 else rng.choice(["Then", "Next", "After that"])
        if kind == "T":
            minutes = rng.choice([30, 45, 60, 90, 120, 20, 40, 150])
            t = Fraction(minutes, 60)
            when = f"{minutes} minutes" if minutes % 60 or rng.random() < 0.5 else f"{minutes // 60} hour" + ("s" if minutes > 60 else "")
            sents.append(f"{lead} {name} {vehicle} at {fmt(v)} km/h for {when}.")
            dist, time = dist + v * t, time + t
        else:
            d = v * Fraction(rng.choice([1, 2, 3, 4, 6]), rng.choice([1, 2, 4]))
            sents.append(f"{lead} {name} {vehicle} {fmt(d)} km at {fmt(v)} km/h.")
            dist, time = dist + d, time + d / v
    if ask_avg and steps >= 5:
        rest = rng.choice([10, 15, 20, 30])
        sents.insert(rng.randint(1, len(sents) - 1) if len(sents) > 1 else 1, f"{name} also stops to rest for {rest} minutes.")
        time += Fraction(rest, 60)
    if ask_avg:
        return sents, "What is the average speed for the whole trip in km/h, including any rest?", dist / time
    if kinds[0] == "T":
        return sents, "How many kilometers does the trip cover in total?", dist
    return sents, "How many minutes does the trip take in total?", time * 60


UNIT_SYSTEMS = {
    # thing, verb-add, verb-use, units {name: size in base}, container
    "volume": ("a tank holds {q} of water", "pours in", "drains", {"liters": 1000, "milliliters": 1}, "bottles"),
    "length": ("a roll of ribbon is {q} long", "tapes on", "cuts off", {"meters": 100, "centimeters": 1}, "equal pieces"),
    "mass": ("a sack holds {q} of flour", "adds", "uses", {"kilograms": 1000, "grams": 1}, "bags"),
}


def _units(rng, steps, scale):
    kind = rng.choice(list(UNIT_SYSTEMS))
    start_tpl, add_verb, use_verb, units, container = UNIT_SYSTEMS[kind]
    big, small = list(units)
    factor = units[big]
    name = rng.choice(NAMES)
    amount = Fraction(rng.randint(3, 8 + 10 * scale) * factor)
    sents = [f"{name} notes that " + start_tpl.format(q=f"{fmt(amount / factor)} {big}") + "."]
    ops = max(0, steps - 1)
    split = ops >= 2 and rng.random() < 0.6
    for _ in range(ops - (1 if split else 0)):
        op = rng.choice(["add", "use", "batch"])
        if op == "add":
            q = Fraction(rng.randint(1, 4 * scale) * rng.choice([50, 100, 250]))
            sents.append(f"Then {name} {add_verb} {fmt(q)} {small}.")
            amount += q
        elif op == "use":
            q = Fraction(rng.randint(1, 3) * factor, rng.choice([1, 2, 4]))
            if q >= amount:
                continue
            sents.append(f"Then {name} {use_verb} {fmt(q / factor)} {big}.")
            amount -= q
        else:
            k, each = rng.randint(2, 6), Fraction(rng.choice([50, 75, 125, 150, 200, 250]))
            if k * each >= amount:
                continue
            sents.append(f"Then {name} {use_verb} {k} portions of {fmt(each)} {small} each.")
            amount -= k * each
    if split:
        k = rng.choice([2, 3, 4, 5, 6, 8])
        sents.append(f"Finally, everything left is divided into {k} {container} of equal size.")
        amount /= k
        target = rng.choice([big, small])
        question = f"How many {target} are in each of the {container}?"
    else:
        target = big if steps == 1 else rng.choice([big, small])
        if steps == 1:
            amount_q = Fraction(rng.randint(1, 3) * factor, rng.choice([2, 4]))
            sents.append(f"Then {name} {use_verb} {fmt(amount_q)} {small}.")
            amount -= amount_q
        question = f"How many {target} are left?"
    return sents, question, amount / units[target]


def _interest(rng, steps, scale):
    name = rng.choice(NAMES)
    bal = Fraction(rng.randint(1, 4 * scale + 2) * 1000)
    sents = [f"{name} deposits ${fmt(bal)} in a savings account."]
    for i in range(steps):
        op = rng.choice(["simple", "compound", "deposit", "withdraw"]) if i else rng.choice(["simple", "compound"])
        if op == "simple":
            r, t = rng.choice([2, 3, 4, 5, 6, 8, 10]), rng.randint(1, 4)
            sents.append(f"For the next {t} year{'s' if t > 1 else ''} the balance earns {r}% simple interest per year (interest is not compounded).")
            bal += bal * Fraction(r * t, 100)
        elif op == "compound":
            r, t = rng.choice([5, 10, 20]), rng.randint(2, 3 if scale < 3 else 4)
            sents.append(f"For the next {t} years it earns {r}% interest compounded annually.")
            bal *= (1 + Fraction(r, 100)) ** t
        elif op == "deposit":
            d = rng.randint(1, 5) * 500
            sents.append(f"Then {name} adds ${d}.")
            bal += d
        else:
            w = rng.randint(1, 5) * 250
            if w >= bal:
                continue
            sents.append(f"Then {name} withdraws ${w}.")
            bal -= w
    return sents, "What is the final balance in dollars?", bal


# ---- TEST families -----------------------------------------------------------------------------

def _count_arrangements(n, constraints):
    return sum(all(c(p) for c in constraints) for p in itertools.permutations(range(n)))


def _counting(rng, steps, scale):
    people = rng.sample(NAMES, 8)
    if steps <= 1:
        cats = rng.sample([("soups", 2, 6), ("salads", 2, 7), ("sandwiches", 3, 9), ("drinks", 2, 8), ("desserts", 2, 6)], 2)
        counts = [rng.randint(lo, hi + scale) for _, lo, hi in cats]
        desc = " and ".join(f"{c} {n}" for (n, _, _), c in zip(cats, counts))
        return [f"A cafe offers {desc}."], "A meal is one item from each category. How many different meals are possible?", Fraction(math.prod(counts))
    if steps == 2:
        n, k = rng.randint(5, 8 + scale), rng.randint(2, 3)
        if rng.random() < 0.5:
            return [f"A club has {n} members."], f"In how many ways can a committee of {k} members be chosen?", Fraction(math.comb(n, k))
        return [f"{n} runners finish a race with no ties."], "In how many ways can the gold, silver and bronze medals be awarded?", Fraction(math.perm(n, 3))
    if steps == 3:
        a, b = rng.randint(4, 8 + scale), rng.randint(4, 8 + scale)
        k1, k2 = rng.randint(1, 3), rng.randint(1, 3)
        return ([f"A school has {a} teachers and {b} parents on a volunteer list."],
                f"How many ways are there to form a committee of {k1} teachers and {k2} parents?",
                Fraction(math.comb(a, k1) * math.comb(b, k2)))
    if steps == 4:
        if rng.random() < 0.5:
            n, m, k = rng.randint(7, 10 + scale), rng.randint(2, 4), rng.randint(3, 4)
            return ([f"A team of {k} is chosen from {n} employees, {m} of whom are managers."],
                    "How many possible teams include at least one manager?", Fraction(math.comb(n, k) - math.comb(n - m, k)))
        letters = rng.sample("ABCDEFGHKLMNPRST", 3)
        reps = [rng.randint(1, 3) for _ in letters]
        word = "".join(l * r for l, r in zip(letters, reps))
        word = "".join(rng.sample(word, len(word)))
        count = math.factorial(len(word)) // math.prod(math.factorial(r) for r in reps)
        return [f"Consider the letters of the string {word}."], "How many distinct strings can be formed by rearranging all of its letters?", Fraction(count)
    # steps >= 5: seating constraints, counted by brute force
    n = 5 if steps == 5 else rng.randint(6, 7)
    names = people[:n]
    pool = []
    a, b, c, d = rng.sample(range(n), 4)
    pool.append((f"{names[a]} and {names[b]} must sit next to each other.", lambda p, a=a, b=b: abs(p.index(a) - p.index(b)) == 1))
    pool.append((f"{names[c]} may not sit at either end.", lambda p, c=c: p.index(c) not in (0, n - 1)))
    pool.append((f"{names[d]} must sit somewhere to the left of {names[a]}.", lambda p, a=a, d=d: p.index(d) < p.index(a)))
    pool.append((f"{names[b]} and {names[c]} may not sit next to each other.", lambda p, b=b, c=c: abs(p.index(b) - p.index(c)) != 1))
    chosen = rng.sample(pool, min(len(pool), steps - 3))
    sents = [f"{n} friends ({', '.join(names)}) sit in a row of {n} chairs."] + [s for s, _ in chosen]
    return sents, "How many seating arrangements satisfy all of these conditions?", Fraction(_count_arrangements(n, [f for _, f in chosen]))


def _mixture(rng, steps, scale):
    name = rng.choice(NAMES)
    if steps <= 2:
        a, b = rng.sample(range(1, 10), 2)
        unit = rng.randint(2, 6 + 4 * scale)
        if steps == 1:
            return ([f"In a jar, the ratio of red beads to blue beads is {a}:{b}.", f"There are {a * unit} red beads."],
                    "How many blue beads are there?", Fraction(b * unit))
        return ([f"{name} mixes juice and water in the ratio {a}:{b}.", f"The finished drink is {(a + b) * unit} mL."],
                "How many mL of juice are in it?", Fraction(a * unit))
    if steps == 3 and rng.random() < 0.5:
        a, b, c = rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 6)
        b2 = rng.randint(1, 6)
        unit = rng.randint(1, 3 + scale)
        x, y, z = a * b2, b * b2, b * c  # A:B = a:b, B:C = b2:c -> A:B:C = a*b2 : b*b2 : b*c
        total = (x + y + z) * unit
        return (["Prize money is shared by Ana, Bo and Cy.", f"Ana's share to Bo's share is {a}:{b}, and Bo's share to Cy's share is {b2}:{c}.",
                 f"The total prize is ${total}."], "How many dollars does Cy get?", Fraction(z * unit))
    vol = Fraction(rng.randint(2, 6 + 2 * scale) * 10)
    conc = Fraction(rng.choice([10, 20, 25, 30, 40, 50]), 100)
    acid = vol * conc
    sents = [f"A tank holds {fmt(vol)} liters of a {fmt(conc * 100)}% salt solution."]
    for _ in range(steps - 1):
        op = rng.choice(["water", "add", "remove", "evaporate"])
        if op == "water":
            w = Fraction(rng.randint(1, 4) * 5)
            sents.append(f"Then {fmt(w)} liters of pure water are added.")
            vol += w
        elif op == "add":
            w, c = Fraction(rng.randint(1, 4) * 5), Fraction(rng.choice([5, 15, 60, 80, 100]), 100)
            sents.append(f"Then {fmt(w)} liters of a {fmt(c * 100)}% salt solution are added.")
            vol, acid = vol + w, acid + w * c
        elif op == "remove":
            w = Fraction(rng.randint(1, 3) * 5)
            if w >= vol:
                continue
            sents.append(f"Then {fmt(w)} liters of the well-mixed solution are poured out.")
            acid -= acid * w / vol
            vol -= w
        else:
            w = Fraction(rng.randint(1, 2) * 5)
            if w >= vol - acid:
                continue
            sents.append(f"Then {fmt(w)} liters of water evaporate (no salt is lost).")
            vol -= w
    if rng.random() < 0.5:
        return sents, "What is the final salt concentration, in percent?", acid / vol * 100
    return sents, "How many liters of salt are in the tank at the end?", acid


# ---- FRESH family ------------------------------------------------------------------------------

def _work(rng, steps, scale):
    n_workers = min(3, 2 + steps // 3)
    names = rng.sample(NAMES, n_workers)
    hours = [rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15]) for _ in names]
    sents = [f"Working alone, {n} can paint a fence in {h} hours." for n, h in zip(names, hours)]
    rates = {n: Fraction(1, h) for n, h in zip(names, hours)}
    if steps <= 1:
        return sents, "If they work together, how many hours do they need?", 1 / sum(rates.values())
    done, elapsed = Fraction(0), Fraction(0)
    for i in range(steps - 1):
        team = rng.sample(names, rng.randint(1, len(names)))
        t = Fraction(rng.choice([1, 2, 3, 1]) * (1 if rng.random() < 0.7 else Fraction(1, 2)))
        rate = sum(rates[m] for m in team)
        if done + rate * t >= 1:
            return sents, "", Fraction(0)  # overshoots; rejected by the exactness check and resampled
        who = " and ".join(team) if len(team) > 1 else team[0] + " alone"
        unit = "hour" if t <= 1 else "hours"
        sents.append(f"{'First' if i == 0 else 'Next'}, {who} work{'s' if len(team) == 1 else ''} for {fmt(t)} {unit}.")
        done, elapsed = done + rate * t, elapsed + t
    finisher = rng.sample(names, rng.randint(1, len(names)))
    who = " and ".join(finisher) if len(finisher) > 1 else finisher[0] + " alone"
    sents.append(f"Then {who} finish{'' if len(finisher) > 1 else 'es'} the job.")
    elapsed += (1 - done) / sum(rates[m] for m in finisher)
    return sents, "How many hours does the whole job take from start to finish?", elapsed


BUILDERS = {
    "math.percent": _percent, "math.rates": _rates, "math.units": _units, "math.interest": _interest,
    "math.counting": _counting, "math.mixture": _mixture, "math.work": _work,
}


def _distract(rng, sents, difficulty):
    used = set()
    for _ in range(rng.randint(*DISTRACTORS[difficulty])):
        tpl = rng.choice([t for t in DISTRACTOR_TEMPLATES if t not in used])
        used.add(tpl)
        line = tpl.format(name=rng.choice(NAMES), n=rng.randint(2, 60))
        sents.insert(rng.randint(1, len(sents)), line)
    return sents


def generate(family: str, difficulty: int, seed: int) -> dict:
    rng = rng_for(family, difficulty, seed)
    scale = difficulty
    for _ in range(MAX_TRIES):
        steps = rng.randint(*STEPS[difficulty])
        sents, question, answer = BUILDERS[family](rng, steps, scale)
        if _is_nice(answer):
            break
    else:
        raise RuntimeError(f"{family} d={difficulty} seed={seed}: no exact answer found in {MAX_TRIES} tries")
    sents = _distract(rng, sents, difficulty)
    task = " ".join(sents) + " " + question + " Give the exact number."
    return {"task": task, "gold": _gold(answer)}

