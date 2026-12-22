"""External anchors: fixed GSM8K and MBPP test subsets, scored pre and post only, never trained on.

Files in data/anchors were drawn once by build() from the public test splits and are committed, so
runs need no network. GSM8K uses the algebra verifier on the integer after '####'. MBPP runs the
dataset's own asserts against the model's function inside the same sandbox as the generator tasks.
"""
import json
import random
import re
from pathlib import Path

from .sandbox import run_solution
from .tasks import SUFFIX, Problem, _check_algebra

DIR = Path(__file__).resolve().parent.parent / "data" / "anchors"


def harness(code, tests, setup=""):
    """A solve(xs) the sandbox can call: solve([i]) runs assert i and returns whether it held."""
    body = "".join(f"    if i == {j}:\n        try:\n            {t.strip()}\n            return True\n        except BaseException:\n            return False\n" for j, t in enumerate(tests))
    return f"{code}\n{setup}\ndef solve(xs):\n    i = xs[0]\n{body}    return False\n"


def _mbpp_ok(text, tests):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return False
    out = run_solution(harness(blocks[-1], tests["asserts"], tests.get("setup", "")), [[i] for i in range(len(tests["asserts"]))])
    return out == json.dumps([True] * len(tests["asserts"]))


def load(n):
    """The first n problems of each anchor file, as Problems with level 0."""
    out = []
    for name, skill in (("gsm8k", "algebra"), ("mbpp", "code")):
        for row in [json.loads(l) for l in open(DIR / f"{name}.jsonl")][:n]:
            out.append(Problem(f"anchor/{name}/{row['id']}", skill, 0, name, row["prompt"], row["answer"]))
    return out


def verify(problem, text):
    return _check_algebra(text, problem.answer) if problem.family == "gsm8k" else _mbpp_ok(text, problem.answer)


def build(src, n=200):
    """One-off: src holds datasets-server row dumps (gsm_*.json, mbpp_*.json) of the test splits."""
    src = Path(src)
    rows = lambda pat: [r["row"] for f in sorted(src.glob(pat), key=lambda f: int(f.stem.split("_")[1])) for r in json.load(open(f))["rows"]]
    gsm = rows("gsm_*.json")
    pick = random.Random("prometheus/anchor/gsm8k").sample(range(len(gsm)), n)
    DIR.mkdir(parents=True, exist_ok=True)
    with open(DIR / "gsm8k.jsonl", "w") as f:
        for i in pick:
            ans = gsm[i]["answer"].split("####")[-1].strip().replace(",", "")
            f.write(json.dumps({"id": f"test-{i}", "prompt": gsm[i]["question"] + SUFFIX["algebra"], "answer": int(ans)}) + "\n")
    mbpp = rows("mbpp_*.json")
    kept = 0
    with open(DIR / "mbpp.jsonl", "w") as f:
        for i in random.Random("prometheus/anchor/mbpp").sample(range(len(mbpp)), len(mbpp)):
            m = mbpp[i]
            tests = {"asserts": m["test_list"], "setup": m["test_setup_code"]}
            if not _mbpp_ok(f"```python\n{m['code']}\n```", tests):  # drop items whose reference fails our harness
                continue
            prompt = (f"{m['text']}\nYour function must pass these tests:\n" + "\n".join(m["test_list"]) +
                      "\nReply with the complete function in one ```python code block.")
            f.write(json.dumps({"id": f"task-{m['task_id']}", "prompt": prompt, "answer": tests}) + "\n")
            kept += 1
            if kept == n:
                break
    return len(pick), kept
