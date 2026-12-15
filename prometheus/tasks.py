"""Procedural problems with known answers, and the deterministic verifiers for them.

Splits never share a random stream. Template families are partitioned:
  study, dev   -> STUDY families (the learner trains on study; the controller may see dev)
  accept       -> ACCEPT families (keep/rollback decisions only)
  test         -> TEST families (final reporting only; not generated during the pilot)
"""
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from .sandbox import run_solution

SKILLS = ("algebra", "code")
LEVELS = (1, 2, 3, 4)
SPLITS = ("study", "dev", "accept", "test")
NAMES = "Ana Ben Chloe Dev Elif Femi Grace Hugo Ines Jun Kofi Lena Mateo Nadia Omar Priya".split()
ITEMS = "marbles stickers shells coins stamps beads cards pencils".split()


@dataclass(frozen=True)
class Problem:
    id: str
    skill: str
    level: int
    family: str
    prompt: str
    answer: object  # int for algebra; list of [input, expected output] pairs for code

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- algebra

def _relations(r, names, base):
    """Each person's amount is defined from the previous person's. Returns values, sentences."""
    vals, text = [base], []
    for prev, cur in zip(names, names[1:]):
        v, kind = vals[-1], r.choice(["more", "fewer", "times", "twice_more"])
        if kind == "fewer" and v < 4:
            kind = "more"
        if kind == "more":
            k = r.randint(2, 15)
            vals.append(v + k)
            text.append(f"{cur} has {k} more than {prev}")
        elif kind == "fewer":
            k = r.randint(1, v - 2)
            vals.append(v - k)
            text.append(f"{cur} has {k} fewer than {prev}")
        elif kind == "times":
            k = r.randint(2, 4)
            vals.append(v * k)
            text.append(f"{cur} has {k} times as many as {prev}")
        else:
            k = r.randint(1, 9)
            vals.append(2 * v + k)
            text.append(f"{cur} has {k} more than twice as many as {prev}")
    return vals, text


def chain(r, L):
    names, item = r.sample(NAMES, L + 1), r.choice(ITEMS)
    vals, text = _relations(r, names, r.randint(3, 20))
    i = r.randrange(len(names))
    return (f"{len(names)} friends collect {item}. {'. '.join(text)}. Together they have "
            f"{sum(vals)} {item}. How many {item} does {names[i]} have?"), vals[i]


def shop(r, L):
    a, b = r.sample(["notebooks", "mugs", "lamps", "scarves", "puzzles"], 2)
    n, m = r.randint(3, 6 + 4 * L), r.randint(3, 6 + 4 * L)
    p, q = r.sample(range(2, 10 + 6 * L), 2)
    total, text = n * p + m * q, f"A shop sells {a} for ${p} each and {b} for ${q} each. "
    if L >= 3:
        k, s = r.choice([(k, s) for k in (2, 3, 4) for s in range(2, 10) if p + k * s != q])  # else no unique answer
        total += k * n * s
        text += f"Bookmarks cost ${s} each, and a customer buys {k} times as many bookmarks as {a}. "
    if L % 2 == 0:
        fee = r.randint(3, 25)
        total += fee
        text += f"Delivery adds a flat ${fee}. "
    return (f"{text}The customer buys {n + m} {a} and {b} combined and pays ${total} in all. "
            f"How many {a} did the customer buy?"), n


def number_puzzle(r, L):
    x = v = r.randint(2, 30)
    steps = []
    for _ in range(L + 1):
        ops = ["add", "mul", "sub"] + [f"div{d}" for d in (2, 3, 4, 5) if v % d == 0 and v > d]
        op, k = r.choice(ops), r.randint(2, 12)
        if op == "add":
            v += k; steps.append(f"add {k}")
        elif op == "sub":
            v -= k; steps.append(f"subtract {k}")
        elif op == "mul":
            k = r.randint(2, 5); v *= k; steps.append(f"multiply the result by {k}")
        else:
            d = int(op[3:]); v //= d; steps.append(f"divide the result by {d}")
    if L == 4:  # unknown on both sides
        k = r.randint(2, 6)
        end = f"The final result equals {k} times my original number " + (
            f"plus {v - k * x}" if v >= k * x else f"minus {k * x - v}")
        # reject identities: the composed map must not have slope k
        f = lambda z: _apply(steps, z)
        if f(x + 60) - f(x) == 60 * k:
            return number_puzzle(r, L)
    else:
        end = f"The final result is {v}"
    return f"I think of a number. I {', then '.join(steps)}. {end}. What is my original number?", x


def _apply(steps, z):
    for s in steps:
        k = int(s.split()[-1])
        z = z + k if s.startswith("add") else z - k if s.startswith("sub") else z * k if s.startswith("mul") else z / k
    return z


def ages(r, L):
    names = r.sample(NAMES, 2 + (L >= 3))
    b, k, n = r.randint(6, 25), r.randint(2, 18), r.randint(2, 12)
    a = b + k
    text = f"{names[0]} is {k} years older than {names[1]}. "
    if L >= 2:
        m = r.randint(2, 3)
        a = m * b + k
        text = f"{names[0]}'s age is {k} more than {m} times {names[1]}'s age. "
    total, cnt = a + b, 2
    if L >= 3:
        c = a - b
        text += f"{names[2]}'s age equals the difference between the other two ages. "
        total, cnt = total + c, 3
    past = L == 4 and n < min(b, a - b)
    when = f"{n} years ago" if past else f"In {n} years"
    total += -n * cnt if past else n * cnt
    verb = "was" if past else "will be"
    return f"{text}{when}, the sum of all their ages {verb} {total}. How old is {names[1]} now?", b


def travel(r, L):
    v, w, t = r.randint(30, 90), r.randint(30, 90), r.randint(2, 6)
    h = r.randint(1, 3) if L >= 2 else 0
    s = r.randint(1, 2) if L >= 3 else 0
    d = v * (t + h) + w * t - s * w * (t > s)
    text = f"Two trains start from towns {d} km apart and travel toward each other on the same line. "
    text += f"The red train goes {v} km/h and the blue train goes {w} km/h. "
    if h:
        text += f"The red train leaves {h} hour{'s' * (h > 1)} before the blue train. "
    if s and t > s:
        text += f"After leaving, the blue train is stopped for a total of {s} hour{'s' * (s > 1)} before they meet. "
    if L == 4:
        return text + "How many km has the red train covered when they meet?", v * (t + h)
    return text + f"How many hours after the {'blue train leaves' if h else 'start'} do they meet?", t


def fence(r, L):
    w, k, c = r.randint(3, 20), r.randint(2, 4), r.randint(1, 12)
    l = k * w + c
    p = 2 * (l + w)
    text = f"A rectangular garden's length is {c} m more than {k} times its width. "
    if L >= 3:
        rate, gate = r.randint(3, 15), r.randint(1, 4) if L == 4 else 0
        if gate:
            text += f"A {gate} m gate needs no fencing. "
        text += f"Fencing the rest of the boundary at ${rate} per metre costs ${rate * (p - gate)}. "
    else:
        text += f"Its perimeter is {p} m. "
    return (text + "What is its width in metres?", w) if L == 1 else (text + "What is its area in square metres?", l * w)


def wages(r, L):
    base, h = r.randint(11, 30), r.randint(20, 40)
    extra, o = r.randint(3, 12), r.randint(2, 12)
    pay = base * h + (base + extra) * o
    text = f"A worker earns a regular hourly rate, and ${extra} per hour more than that for overtime. "
    text += f"In one week the worker does {h} regular hours and {o} overtime hours"
    if L >= 2:
        b = r.randint(10, 90); pay += b; text += f", and gets a ${b} bonus"
    if L >= 3:
        t = r.randint(5, 60); pay -= t; text += f", and ${t} is deducted for equipment"
    text += f". The total received is ${pay}. "
    if L == 4:
        return text + "How many dollars came from overtime hours alone?", (base + extra) * o
    return text + "What is the regular hourly rate in dollars?", base


def ratio(r, L):
    a, b = r.sample(range(2, 9), 2)
    u, c = r.randint(3, 15), r.randint(2, 7)
    text = f"A box holds red and blue tiles in the ratio {a} to {b}. "
    if L == 1:
        return text + f"There are {(a + b) * u} tiles. How many are red?", a * u
    if L == 2:
        return text + f"There are {abs(a - b) * u} {'more' if a > b else 'fewer'} red tiles than blue tiles. How many tiles are there?", (a + b) * u
    add = r.randint(2, 20)
    text += f"After {add} red tiles are added, "
    if L == 3:
        return text + f"the box holds {(a + b) * u + add} tiles. How many red tiles are there now?", a * u + add
    return text + (f"the number of red tiles plus {c} times the number of blue tiles is {a * u + add + c * b * u}. "
                   "How many tiles were in the box at first?"), (a + b) * u


ALGEBRA = {"study": [chain, shop, number_puzzle, ages], "accept": [travel, fence], "test": [wages, ratio]}


# ---------------------------------------------------------------- code
# Each entry: (description, function). {k} is filled with a small integer.

def _dedupe(x, k): return list(dict.fromkeys(x))
def _runmax(x, k): return [max(x[:i + 1]) for i in range(len(x))]
def _swap(x, k):
    x = x[:]
    for i in range(0, len(x) - 1, 2):
        x[i], x[i + 1] = x[i + 1], x[i]
    return x
def _rle(x, k):
    out = []
    for v in x:
        if not out or out[-1] != v:
            out.append(v)
    return out


TRANSFORMS = {
    "study": [
        ("keep only the even numbers", lambda x, k: [v for v in x if v % 2 == 0]),
        ("remove every number smaller than {k}", lambda x, k: [v for v in x if v >= k]),
        ("multiply every number by {k}", lambda x, k: [v * k for v in x]),
        ("subtract {k} from every number", lambda x, k: [v - k for v in x]),
        ("remove duplicates, keeping only the first occurrence of each number", _dedupe),
        ("reverse the list", lambda x, k: x[::-1]),
        ("sort the list from largest to smallest", lambda x, k: sorted(x, reverse=True)),
        ("keep only the first {k} numbers (or all of them if there are fewer)", lambda x, k: x[:k]),
        ("replace every negative number with its absolute value", lambda x, k: [abs(v) for v in x]),
        ("add to each number its 0-based position in the list", lambda x, k: [v + i for i, v in enumerate(x)]),
        ("replace each number with the smaller of itself and its right neighbour, using the original values (the last number is unchanged)", lambda x, k: [min(x[i:i + 2]) for i in range(len(x))]),
        ("write each number twice in a row", lambda x, k: [v for v in x for _ in range(2)]),
    ],
    "accept": [
        ("replace each number with the largest number seen so far, including itself", _runmax),
        ("swap each pair of neighbours (positions 0 and 1, positions 2 and 3, and so on), leaving an unpaired last number in place", _swap),
        ("keep only the numbers whose 0-based position is a multiple of {k}", lambda x, k: x[::k]),
        ("move the last number to the front", lambda x, k: x[-1:] + x[:-1]),
        ("replace each number with the remainder when its absolute value is divided by {k}", lambda x, k: [abs(v) % k for v in x]),
        ("keep only the numbers divisible by {k}", lambda x, k: [v for v in x if v % k == 0]),
        ("add {k} to every number", lambda x, k: [v + k for v in x]),
        ("sort the list from smallest to largest", lambda x, k: sorted(x)),
        ("change the sign of every number", lambda x, k: [-v for v in x]),
        ("drop the smallest number (only its first occurrence)", lambda x, k: [v for i, v in enumerate(x) if i != x.index(min(x))]),
    ],
    "test": [
        ("collapse each run of equal neighbouring numbers into a single number", _rle),
        ("replace the list with the differences between each number and the one before it (one item shorter; empty if there are fewer than two numbers)", lambda x, k: [b - a for a, b in zip(x, x[1:])]),
        ("square every number", lambda x, k: [v * v for v in x]),
        ("remove every number greater than 10", lambda x, k: [v for v in x if v <= 10]),
        ("keep only the last {k} numbers (or all of them if there are fewer)", lambda x, k: x[-k:]),
        ("add 1 to every odd number and leave even numbers unchanged", lambda x, k: [v + v % 2 for v in x]),
        ("limit every number to the range from -{k} to {k}", lambda x, k: [max(-k, min(k, v)) for v in x]),
        ("move the first {k} numbers to the end, keeping their order (do nothing if there are fewer than {k} numbers)", lambda x, k: x[k:] + x[:k] if len(x) >= k else x),
        ("replace each number with the sum of itself and all numbers before it", lambda x, k: [sum(x[:i + 1]) for i in range(len(x))]),
        ("keep only the numbers strictly greater than their left neighbour (the first number is dropped)", lambda x, k: [b for a, b in zip(x, x[1:]) if b > a]),
    ],
}
REDUCERS = {
    "study": [("the resulting list", lambda x, k: x), ("the sum of the resulting numbers (0 if there are none)", lambda x, k: sum(x)),
              ("how many numbers remain", lambda x, k: len(x)), ("the largest resulting number, or 0 if the list is empty", lambda x, k: max(x, default=0))],
    "accept": [("the resulting list", lambda x, k: x), ("the difference between the largest and smallest resulting numbers, or 0 if the list is empty", lambda x, k: max(x) - min(x) if x else 0),
               ("how many of the resulting numbers are odd", lambda x, k: sum(v % 2 for v in x))],
    "test": [("the resulting list", lambda x, k: x), ("the second largest distinct resulting number, or 0 if there are fewer than two distinct numbers", lambda x, k: (sorted(set(x))[-2] if len(set(x)) > 1 else 0)),
             ("the sum of the resulting numbers at even 0-based positions (0 if there are none)", lambda x, k: sum(x[::2]))],
}
STEPS_PER_LEVEL = {1: 1, 2: 2, 3: 4, 4: 6}


def code_problem(r, L, group):
    n = STEPS_PER_LEVEL[L]
    steps = [(d, f, r.randint(2, 5)) for d, f in r.sample(TRANSFORMS[group], n)]
    rd, rf = r.choice(REDUCERS[group])

    def ref(x):
        # "drop the smallest" and friends are undefined on empty lists; every step maps [] to []
        for _, f, k in steps:
            x = f(x, k) if x else []
        return rf(x, 0)

    inputs = [[], [r.randint(-9, 9)]] + [[r.randint(-12, 20) for _ in range(r.randint(4, 12))] for _ in range(8)]
    inputs[-1] = inputs[-1] + inputs[-1][:3]  # guarantee duplicates
    cases = [[x, ref(x)] for x in inputs]
    if len({json.dumps(o) for _, o in cases[2:]}) < 3:  # near-constant outputs are guessable
        return code_problem(r, L, group)
    lines = "\n".join(f"{i}. {d.format(k=k)}" for i, (d, _, k) in enumerate(steps, 1))
    prompt = (f"Write a Python function `solve(xs)` that takes a list of integers `xs` and applies these steps in order:\n{lines}\n"
              f"Then return {rd}. An empty list stays empty after every step.\n"
              f"Example: solve({cases[2][0]}) should return {cases[2][1]}.")
    return prompt, cases


# ---------------------------------------------------------------- public API

SUFFIX = {"algebra": "\nReason step by step, then give the final answer as a single integer in \\boxed{}.",
          "code": "\nReply with the complete function in one ```python code block."}


def make(split, skill, level, seed):
    assert split in SPLITS and skill in SKILLS and level in LEVELS
    r = random.Random(f"prometheus/{split}/{skill}/{level}/{seed}")
    group = "study" if split == "dev" else split
    if skill == "algebra":
        fam = r.choice(ALGEBRA[group])
        text, ans = fam(r, level)
        name = fam.__name__
    else:
        (text, ans), name = code_problem(r, level, group), f"pipeline_{group}"
    return Problem(f"{split}/{skill}/{level}/{seed}", skill, level, name, text + SUFFIX[skill], ans)


def make_set(split, skill, per_level, seed0=0, levels=LEVELS, exclude=()):
    """Unique prompts, also disjoint from `exclude` (an iterable of prompts)."""
    seen, out = set(exclude), []
    for L in levels:
        n, s = 0, seed0
        while n < per_level:
            p = make(split, skill, L, s)
            s += 1
            assert s - seed0 < 50 * per_level + 1000, "generator exhausted"
            if p.prompt not in seen:
                seen.add(p.prompt); out.append(p); n += 1
    return out


NUM = r"-?\d[\d,]*(?:\.\d+)?"


def boxed(text):
    """The number in the last \\boxed{}, or None. Units and currency signs are ignored; expressions are not accepted."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    s = re.sub(r"\\(text|mathrm)\s*\{[^}]*\}", "", text[i + 7:i + 80])
    m = re.match(rf"\s*\\?\$?\s*({NUM})\s*[^\d}}/*+^-]*\}}", s)
    return float(m[1].replace(",", "")) if m else None


def _check_algebra(text, answer):
    """Format-insensitive: without a \\boxed{} the last number in the text is the answer, so a model
    cannot appear to improve merely by learning the output format. format_ok() tracks compliance."""
    if "\\boxed{" in text:
        return boxed(text) == answer
    nums = re.findall(NUM, text)
    return bool(nums) and float(nums[-1].replace(",", "")) == answer


def format_ok(problem, text):
    return boxed(text) is not None if problem.skill == "algebra" else extract_code(text) is not None


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    blocks = [b for b in blocks if "def solve" in b]
    return blocks[-1] if blocks else None


def _check_code(text, cases):
    code = extract_code(text)
    if code is None:
        return False
    out = run_solution(code, [c[0] for c in cases])
    return out is not None and out == json.dumps([c[1] for c in cases])


def verify(problem, text):
    return (_check_algebra if problem.skill == "algebra" else _check_code)(text, problem.answer)


def verify_many(problems, texts, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(verify, problems, texts))
