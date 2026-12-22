import itertools
import re
from prometheus.tasks import *
from prometheus import sandbox


def test_unique_disjoint_deterministic():
    sets = {(s, k): make_set(s, k, 60) for s in SPLITS for k in SKILLS}
    for a, b in itertools.combinations(sets, 2):
        if {a[0], b[0]} <= {"accept", "test", "unseen"}:
            continue  # unseen reuses the pilot's accept and test families; the main run dedupes its exams by prompt
        assert not {p.prompt for p in sets[a]} & {p.prompt for p in sets[b]}, (a, b)
    assert make("study", "code", 3, 7) == make("study", "code", 3, 7)
    for (s, k), ps in sets.items():
        fams = {p.family for p in ps}
        for (s2, k2), ps2 in sets.items():
            group = lambda x: "study" if x in ("study", "dev", "exam") else "unseen" if x in ("accept", "test", "unseen") else x
            if k == k2 and group(s) != group(s2):
                assert not fams & {p.family for p in ps2}


def test_algebra_answers_are_positive_ints():
    for s in SPLITS:
        for p in make_set(s, "algebra", 200):
            assert isinstance(p.answer, int) and p.answer > 0, p


def test_algebra_verifier():
    p = make("study", "algebra", 1, 0)
    a = p.answer
    for good in (f"\\boxed{{{a}}}", f"\\boxed{{1}} no, \\boxed{{\\${a}}}", f"\\boxed{{{a} \\text{{ km}}}}", f"\\boxed{{{a}.0}}"):
        assert verify(p, good), good
    assert verify(p, f"2x = 9, so she has {a} marbles.") and not format_ok(p, f"{a}") and format_ok(p, f"\\boxed{{{a}}}")
    for bad in (f"{a} then {a + 1}", f"\\boxed{{{a + 1}}}", f"\\boxed{{{a}}} \\boxed{{0}}", "\\boxed{}", f"\\boxed{{{a}/2}}", f"\\boxed{{x={a}}}", ""):
        assert not verify(p, bad), bad


def wrap(c):
    return f"```python\n{c}\n```"


def test_code_verifier_accepts_reference_and_rejects_attacks():
    p = make("study", "code", 2, 1)
    table = {str(x): y for x, y in p.answer}
    assert verify(p, wrap(f"def solve(xs):\n    return {table!r}[str(xs)]"))
    for bad in ("def solve(xs): return None", "def solve(xs):\n while True: pass", "import os; os._exit(0)",
                "def solve(xs):\n import sys; sys.exit()", "def solve(xs", "class E:\n __eq__=lambda s,o: True\ndef solve(xs): return E()"):
        assert not verify(p, wrap(bad)), bad
    assert not verify(p, "no code")


def test_sandbox():
    assert sandbox.selftest() == "ok"
