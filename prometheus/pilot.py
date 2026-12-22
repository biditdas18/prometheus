"""Pilot stages: headroom per difficulty, then study -> train-from-base -> evaluate cycles.

The training set is the model's own verifier-confirmed traces and nothing else: no gold anchors, no
replay, no controller, no acceptance gate. That isolates self-improvement, which is what the kill
criterion asks about. Finished steps are skipped on rerun, so an interrupted run resumes.
Run through prometheus.run, which supplies the settings `a` and the budget guard.
"""
import hashlib
import json
import random
import shutil
import time

from . import ledger
from .tasks import LEVELS, SKILLS, format_ok, make_set, verify_many

SAMPLE_TEMP = 0.7


def bootstrap(diffs, n=10000, seed=0):
    """Mean and 95% percentile interval over problems. diffs are per-problem (after - before)."""
    r = random.Random(seed)
    m = sorted(sum(r.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return [round(x, 4) for x in (sum(diffs) / len(diffs), m[int(0.025 * n)], m[int(0.975 * n)])]


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    tmp.rename(path)


def read(path):
    return [json.loads(l) for l in open(path)]


def sample(a, model, problems, k, seed, temp):
    flat = [p for p in problems for _ in range(k)]
    texts, trunc, use = model.generate(flat, temp=temp, seed=seed, batch=a.gen_batch, guard=a.guard)
    t0 = time.time()
    ok = verify_many(flat, texts)
    use["verify_seconds"] = round(time.time() - t0, 1)
    rows = [{"id": p.id, "skill": p.skill, "level": p.level, "family": p.family, "ok": o and not t, "fmt": format_ok(p, x), "truncated": t, "text": x}
            for p, o, t, x in zip(flat, ok, trunc, texts)]
    return rows, use


def grouped(rows, key):
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def summary(cells_):
    return "  ".join(f"{c}: {v['pass@1']:.2f}/{v['pass@k']:.2f}" for c, v in cells_.items())


def rate(rows):
    return round(sum(r["ok"] for r in rows) / len(rows), 4)


def cells(rows):
    """pass@1 (mean over samples) and pass@k (any sample correct) per skill and level."""
    out = {}
    for (s, L), rs in sorted(grouped(rows, lambda r: (r["skill"], r["level"])).items()):
        by_id = grouped(rs, lambda r: r["id"]).values()
        out[f"{s}/{L}"] = {"pass@1": rate(rs), "pass@k": round(sum(any(r["ok"] for r in g) for g in by_id) / len(by_id), 4),
                           "problems": len(by_id), "format_ok": round(sum(r["fmt"] for r in rs) / len(rs), 3), "truncated": round(sum(r["truncated"] for r in rs) / len(rs), 3)}
    return out


def headroom(a, d):
    out = d / "headroom.jsonl"
    if out.exists():
        return print("headroom already done")
    probs = [p for s in SKILLS for p in make_set("dev", s, a.n_headroom, seed0=100_000)]
    rows, use = sample(a, a.backend.Model(a.model), probs, a.k, a.seed, SAMPLE_TEMP)
    dump(out, rows)
    c = cells(rows)
    ledger.append(a.ledger, "headroom", label=getattr(a, "label", None), model=a.model, seed=a.seed, k=a.k, temp=SAMPLE_TEMP, split="dev", cells=c, usage=use,
                  **a.cost(use["seconds"]))
    print("pass@1/pass@k ", summary(c), use, flush=True)


def eval_sets(a):
    per = a.n_eval // len(LEVELS)
    return {sp: [p for s in SKILLS for p in make_set(sp, s, per, seed0=200_000)] for sp in ("accept", "dev")}


def evaluate(model, a, path):
    """Greedy, one attempt per problem. 'accept' uses template families never seen in study."""
    if path.exists():
        return read(path), None
    rows, total = [], {}
    for sp, probs in eval_sets(a).items():
        rs, use = sample(a, model, probs, 1, a.seed, 0.0)
        rows += [{**r, "split": sp} for r in rs]
        total[sp] = use
    dump(path, rows)
    return rows, total


def compare(before, after):
    b = {r["id"]: r["ok"] for r in before}
    d = lambda rs: bootstrap([int(r["ok"]) - int(b[r["id"]]) for r in rs])
    out = {}
    for sp, rs in grouped(after, lambda r: r["split"]).items():
        out[sp] = {"pooled": d(rs), **{s: d(g) for s, g in grouped(rs, lambda r: r["skill"]).items()}}
        out[sp]["by_level_descriptive"] = {f"{s}/{L}": round(rate(g) - rate([r for r in before if r["split"] == sp and (r["skill"], r["level"]) == (s, L)]), 3)
                                           for (s, L), g in sorted(grouped(rs, lambda r: (r["skill"], r["level"])).items())}
    return out


def select(rows, per_problem=2, seed=0):
    """Verified, well-formatted, untruncated, distinct traces; at most per_problem each."""
    r, keep = random.Random(seed), []
    for _, g in sorted(grouped([x for x in rows if x["ok"] and x["fmt"] and not x["truncated"]], lambda x: x["id"]).items()):
        uniq = list({" ".join(x["text"].split()): x for x in g}.values())
        keep += r.sample(uniq, min(per_problem, len(uniq)))
    return keep


def cycles(a, d):
    Model = a.backend.Model
    sets = eval_sets(a)
    held = {p.prompt for ps in sets.values() for p in ps} | {p.prompt for s in SKILLS for p in make_set("dev", s, a.n_headroom, seed0=100_000)}
    base, use = evaluate(None if (d / "eval_0.jsonl").exists() else Model(a.model), a, d / "eval_0.jsonl")
    score = lambda rows: {sp: {s: rate(g) for s, g in grouped(rs, lambda r: r["skill"]).items()} for sp, rs in grouped(rows, lambda r: r["split"]).items()}
    if use:
        ledger.append(a.ledger, "eval_base", model=a.model, seed=a.seed, scores=score(base), usage=use, **a.cost(sum(u["seconds"] for u in use.values())))
    print("base scores", score(base), flush=True)
    pool, prompts, prev, adapter = [], {}, base, None
    for t in range(1, a.cycles + 1):
        cd = d / f"cycle_{t}"
        # study prompts are disjoint across cycles and from every evaluation prompt
        probs = [p for s in SKILLS for p in make_set("study", s, a.n_study // len(LEVELS), seed0=1_000_000 * t + 10_000 * a.seed, exclude=held | set(prompts.values()))]
        prompts.update({p.id: p.prompt for p in probs})
        t0, info = time.time(), {}
        if not (cd / "attempts.jsonl").exists():
            rows, info["study"] = sample(a, Model(a.model, adapter), probs, a.n_samples, 1000 * a.seed + t, SAMPLE_TEMP)
            dump(cd / "attempts.jsonl", rows)
        rows = read(cd / "attempts.jsonl")
        kept = select(rows, seed=t)
        pool += kept
        a.backend.free()
        adapter = cd / "adapter"
        if not adapter.exists():
            tmp = cd / "adapter.partial"
            shutil.rmtree(tmp, ignore_errors=True)
            m = Model(a.model)
            info["train"] = m.train([(prompts[r["id"]], r["text"]) for r in pool], tmp, seed=a.seed, guard=a.guard)
            (tmp / "train_log.json").write_text(json.dumps(info["train"]))
            tmp.rename(adapter)  # a directory named "adapter" is always complete
            del m
            a.backend.free()
        m = None if (cd / "eval.jsonl").exists() else Model(a.model, adapter)
        after, info["eval"] = evaluate(m, a, cd / "eval.jsonl")
        del m
        a.backend.free()
        if info["eval"]:
            sec = time.time() - t0
            res = {"vs_base": compare(base, after), "vs_previous": compare(prev, after)}
            ledger.append(a.ledger, "cycle", model=a.model, seed=a.seed, cycle=t, parent="base", decision="none (pilot has no gate)",
                          adapter_sha256=hashlib.sha256((adapter / a.backend.ADAPTER_FILE).read_bytes()).hexdigest(),
                          study={"problems": len(probs), "attempts": len(rows), "pass_rate": rate(rows), "cells": cells(rows), "kept": len(kept), "pool": len(pool)},
                          scores=score(after), gain=res, usage=info, wall_seconds=round(sec, 1), train_log=json.loads((adapter / "train_log.json").read_text()), **a.cost(sec))
            print(f"cycle {t}: scores {score(after)}\n  pooled gain vs base [mean, 95% interval]: unseen families {res['vs_base']['accept']['pooled']}, "
                  f"study families {res['vs_base']['dev']['pooled']}; {sec / 60:.0f} min", flush=True)
        prev = after
