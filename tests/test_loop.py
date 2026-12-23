"""The main-run loop end to end on a fake model: gate, rollback, quarantine, cap, resume, ledger chain.

The fake answers a problem correctly with a probability that depends on which adapter is loaded,
so one cycle can be made to collapse on dev and trip the gate. No model weights, no GPU.
"""
import json
import random
import types
from pathlib import Path

import numpy as np
import pytest

from prometheus import ledger, loop
from prometheus.tasks import make

ADAPTER_FILE = "adapter.bin"


def make_backend(quality):
    class Model:
        def __init__(self, repo, adapter=None):
            self.q = quality(Path(adapter).parent.name if adapter else "base")

        def generate(self, problems, temp=0.0, seed=0, batch=64, guard=lambda: None):
            r, texts = random.Random(seed), []
            for p in problems:
                guard()
                good = r.random() < self.q
                if p.family in ("gsm8k", "mbpp"):
                    texts.append("no answer")
                elif p.skill == "algebra":
                    texts.append(f"\\boxed{{{p.answer if good else p.answer + 1}}}")
                else:
                    table = {str(x): (y if good else None) for x, y in p.answer}
                    texts.append(f"```python\ndef solve(xs):\n    return {table!r}[str(xs)]\n```")
            return texts, [False] * len(texts), {"seconds": 1.0, "tokens_in": 10, "tokens_out": 10}

        def train(self, pairs, out_dir, seed=0, guard=lambda: None):
            Path(out_dir).mkdir(parents=True)
            (Path(out_dir) / ADAPTER_FILE).write_text(json.dumps(sorted(pairs)))
            return {"seconds": 1.0, "examples": len(pairs), "tokens_trained": len(pairs), "peak_memory_gb": None}

    return types.SimpleNamespace(Model=Model, ADAPTER_FILE=ADAPTER_FILE, free=lambda: None)


def settings(tmp, quality, **kw):
    a = types.SimpleNamespace(model="fake", seed=7, label="test", ledger=tmp / "ledger.jsonl", guard=lambda: None, usd_per_hour=0.0,
                              cost=lambda s: {"usd": 0.0}, project=lambda a, t, c: None, interrupt_after=None, backend=make_backend(quality),
                              conditions=["C2", "C4"], cycles=4, n_study=16, n_samples=2, pool_cap=20, n_exam=1, n_unseen=1, n_dev=8,
                              n_anchor=2, eval_seed0=5000, curriculum_floor=0.1, gate_min_drop=0.02, n_headroom=1, gen_batch=8)
    a.__dict__.update(kw)
    return a


def quality(name):
    return 0.05 if name == "cycle_2" else 0.8  # cycle 2's adapter collapses


def cycles(path, cond):
    return [r for r in map(json.loads, open(path)) if r["event"] == "cycle" and r["condition"] == cond]


def test_gate_quarantine_cap_and_resume(tmp_path):
    full = tmp_path / "full"
    loop.run(settings(full, quality), full)
    ledger.verify(full / "ledger.jsonl")
    c2, c4 = cycles(full / "ledger.jsonl", "C2"), cycles(full / "ledger.jsonl", "C4")
    assert [r["decision"] for r in c2] == ["accept", "rollback", "accept", "accept"]
    assert [r["decision"] for r in c4] == ["accept"] * 4  # C4 has no gate
    q = c2[1]["pool"]["quarantined_this_cycle"]
    assert q > 0 and c2[2]["pool"]["quarantined_total"] == q
    assert c2[2]["state"]["counts"] != c4[2]["state"]["counts"] and c4[0]["state"]["counts"] == c2[0]["state"]["counts"]
    assert (full / "C2" / "cycle_2" / "quarantined.jsonl").exists()
    assert all(r["pool"]["trained_on"] <= 20 for r in c2 + c4) and any(r["pool"]["cap_bound"] for r in c4)

    # interrupted after C2 cycle 2, then resumed: every saved state equals the uninterrupted run's
    part = tmp_path / "part"
    with pytest.raises(loop.Interrupted):
        loop.run(settings(part, quality, interrupt_after="C2:2"), part)
    loop.run(settings(part, quality), part)
    for cond in ("C2", "C4"):
        for t in range(1, 5):
            s = lambda root: json.loads((root / cond / f"cycle_{t}" / "state.json").read_text())
            assert s(full) == s(part), (cond, t)
    assert len(cycles(part / "ledger.jsonl", "C2")) == 4  # no duplicate entries after resume
    assert any(r["event"] == "resume_check" for r in map(json.loads, open(part / "ledger.jsonl")))


def test_quarantined_traces_are_not_trained_on(tmp_path):
    seen = []

    def spy(q):
        b = make_backend(q)
        orig = b.Model.train

        def train(self, pairs, out_dir, seed=0, guard=lambda: None):
            seen.append((Path(out_dir).parent.name, set(pairs)))
            return orig(self, pairs, out_dir, seed, guard)
        b.Model.train = train
        return b

    a = settings(tmp_path, quality, conditions=["C2"], pool_cap=10_000)
    a.backend = spy(quality)
    loop.run(a, tmp_path)
    prompt = lambda i: make(i.split("/")[0], i.split("/")[1], int(i.split("/")[2]), int(i.split("/")[3])).prompt
    bad = {(prompt(r["id"]), r["text"]) for r in loop.read(tmp_path / "C2" / "cycle_2" / "quarantined.jsonl")}
    later = set().union(*(texts for name, texts in seen if name in ("cycle_3", "cycle_4")))
    assert bad and not bad & later


def test_shares_and_cap():
    s = loop.shares({1: 0.0, 2: 0.1, 3: 0.5, 4: 0.9}, 0.1)
    assert abs(sum(s.values()) - 1) < 1e-9 and min(s.values()) >= 0.1 - 1e-12 and s[4] > s[3]
    assert sum(loop.level_counts(50, s).values()) == 50
    pool = [{"id": f"{i}", "text": "x", "skill": "algebra" if i % 3 else "code", "level": 1 + i % 4, "origin": 1} for i in range(100)]
    a, bound = loop.cap_pool(pool, 30, "s")
    assert bound and len(a) == 30 and a == loop.cap_pool(pool, 30, "s")[0]
    assert loop.cap_pool(pool, 200, "s") == (pool, False)


def test_analysis_runs_on_a_finished_run(tmp_path):
    from prometheus import analysis
    a = settings(tmp_path, quality)
    loop.run(a, tmp_path / "fake" / "test_seed7")
    rep = analysis.report(tmp_path, "test")
    c2 = rep["conditions"]["C2"]
    assert len(c2["C_exam_mean"]) == 5 and c2["decisions"][7][1] == "rollback"
    assert set(c2["unseen_families_final"]["per_family"])
    assert "efficiency_threshold_met" in rep["thresholds"]
    # saturation forms recover a known curve
    t = np.arange(9.0)
    sat = analysis.saturation(list(0.3 + 0.4 * (1 - np.exp(-0.7 * t))))
    assert sat["exponential"]["test_rmse"] < 1e-3


@pytest.mark.parametrize("config", ["main", "smoke8"])
def test_evaluation_sets_are_disjoint_at_configured_sizes(config):
    """The main-scale sets once repeated a level-1 prompt across exam and dev; the smoke's small sets did not."""
    import yaml
    a = types.SimpleNamespace(**yaml.safe_load(open(Path(__file__).parent.parent / "configs" / f"{config}.yaml"))["main"])
    sets = loop.eval_sets(a)
    loop.check_disjoint(sets)
    assert {k: len(v) for k, v in sets.items()} == {"exam": 8 * a.n_exam, "unseen": 64 * a.n_unseen, "dev": 8 * a.n_dev}


def test_unseen_gains_pair_items_within_their_family():
    """Unseen ids repeat across families; pairing by id alone compared items from different families."""
    before = [{"id": "unseen/algebra/1/0", "family": f, "ok": ok} for f, ok in (("coins", 1), ("ratio", 0))]
    after = [{"id": "unseen/algebra/1/0", "family": f, "ok": ok} for f, ok in (("coins", 1), ("ratio", 0))]
    assert loop.paired(before, after) == [0, 0]
    assert loop.ratio_ci(before, after)[0] == 1.0
