"""Main-run conditions, as pre-registered on Dec 19, 2026 (docs/PRE_REGISTRATION.md).

Per seed: base evaluation (cycle 0, shared by all conditions), then each condition's cycles, then C0
(the frozen base) evaluated again at the last cycle, then external anchors on base and final models.

  C4  plain iterated rejection-sampling fine-tuning: uniform levels, every update accepted.
  C2  PROMETHEUS loop: levels weighted by the previous cycle's study failure rate, and a rollback
      gate on the dev set; traces from a rejected cycle are quarantined from all later training.
  The gate and quarantine are the asymmetry under test (amendment of Dec 22, 2026).

Shared by both: fresh study problems every cycle, sampling from the current accepted model, at most
two verified traces per problem, accumulated pool, the same stratified cap, retraining from base,
and the same evaluations every cycle. `exam` (practised families) and `unseen` are measurement only:
nothing reads them to decide anything. `dev` (practised families, own random stream) is the only
evaluation C2's gate reads.

Every step writes one file atomically and is skipped when the file exists, so a rerun resumes.
A finished cycle saves state.json; on resume the rebuilt state must equal it, or the run stops.
"""
import hashlib
import json
import random
import re
import shutil
import time

from . import anchors, ledger
from .pilot import SAMPLE_TEMP, bootstrap, cells, dump, grouped, rate, read, select
from .tasks import LEVELS, SKILLS, STUDY_FAMILIES, UNSEEN_FAMILIES, format_ok, make, make_set, verify_many


class Interrupted(Exception):
    pass


# ---------------------------------------------------------------- problem sets

def eval_sets(a):
    """Fixed for the whole run: same problems every cycle and in every condition."""
    exam = [p for s in SKILLS for p in make_set("exam", s, a.n_exam, seed0=a.eval_seed0)]
    unseen = []
    for s in SKILLS:
        for f in UNSEEN_FAMILIES[s]:
            unseen += make_set("unseen", s, a.n_unseen, seed0=a.eval_seed0, family=f, exclude={p.prompt for p in unseen})
    # dev and exam share the study families, and small level-1 templates can repeat across streams:
    # dev skips any prompt already in the exam, so the two sets never share an item
    dev = [p for s in SKILLS for p in make_set("dev", s, a.n_dev, seed0=a.eval_seed0 + 300_000, exclude={q.prompt for q in exam})]
    return {"exam": exam, "unseen": unseen, "dev": dev}


def check_disjoint(sets, study=()):
    """Raise unless families and prompts keep study, practised exams and unseen exams apart."""
    for s in SKILLS:
        assert not set(STUDY_FAMILIES[s]) & set(UNSEEN_FAMILIES[s]), "study and unseen families overlap"
    assert {p.family for p in sets["exam"] + sets["dev"]} <= {f for s in SKILLS for f in STUDY_FAMILIES[s]}
    assert {p.family for p in sets["unseen"]} <= {f for s in SKILLS for f in UNSEEN_FAMILIES[s]}
    assert all(p.id.startswith(sp + "/") for sp, k in (("exam", "exam"), ("unseen", "unseen"), ("dev", "dev")) for p in sets[k])
    held = [p.prompt for ps in sets.values() for p in ps]
    assert len(held) == len(set(held)), "an evaluation prompt appears twice"
    held = set(held)
    for p in study:
        assert p.id.startswith("study/") and p.family in STUDY_FAMILIES[p.skill] and p.prompt not in held, p.id


def shares(weights, floor):
    """Proportional to weight, then any level under the floor is raised to it and the others are
    rescaled to fill the rest (repeated until stable). Uniform if every weight is zero."""
    tot = sum(weights.values())
    w = {L: (weights[L] / tot if tot else 1 / len(weights)) for L in weights}
    fixed = set()
    while True:
        low = {L for L in w if L not in fixed and w[L] < floor}
        if not low:
            return w
        fixed |= low
        free = [L for L in w if L not in fixed]
        rest, mass = 1 - floor * len(fixed), sum(w[L] for L in free)
        w = {L: floor if L in fixed else (w[L] / mass * rest if mass else rest / len(free)) for L in w}


def level_counts(n, share):
    """Integer counts summing to n, largest remainder, ties to the lower level. Deterministic."""
    exact = {L: share[L] * n for L in LEVELS}
    out = {L: int(exact[L]) for L in LEVELS}
    for L in sorted(LEVELS, key=lambda L: (-(exact[L] - out[L]), L))[:n - sum(out.values())]:
        out[L] += 1
    return out


def curriculum(a, cond, prev_attempts):
    """Problems per (skill, level), same total per skill in both conditions. C4 and cycle 1: uniform.
    C2: within each skill, proportional to the previous cycle's verified-failure rate per level, with a
    floor of curriculum_floor of that skill's problems per level. Returns counts and failure rates."""
    per, counts, fail = a.n_study // len(SKILLS), {}, {}
    for s in SKILLS:
        f = {L: 1 - rate(g) for L in LEVELS if (g := [r for r in prev_attempts if (r["skill"], r["level"]) == (s, L)])}
        fail.update({f"{s}/{L}": round(v, 4) for L, v in f.items()})
        adapt = cond == "C2" and len(f) == len(LEVELS)
        sh = shares(f, a.curriculum_floor) if adapt else {L: 1 / len(LEVELS) for L in LEVELS}
        counts.update({(s, L): n for L, n in level_counts(per, sh).items()})
    return counts, fail


def skeleton(prompt):
    return re.sub(r"\d+", "#", prompt)


def study_problems(a, t, counts, exclude, skeletons):
    """Fresh problems, disjoint from every evaluation prompt and every earlier study prompt."""
    probs, draws, dups = [], 0, 0
    for (s, L), n in sorted(counts.items()):
        seed = 1_000_000 * t + 10_000 * a.seed
        while sum(p.level == L and p.skill == s for p in probs) < n:
            p = make("study", s, L, seed)
            seed, draws = seed + 1, draws + 1
            if p.prompt in exclude:
                dups += 1
                continue
            exclude.add(p.prompt)
            probs.append(p)
    novel = sum(skeleton(p.prompt) not in skeletons for p in probs)
    return probs, {"draws": draws, "duplicates_rejected": dups, "duplicate_rate": round(dups / draws, 4),
                   "skeleton_novelty_rate": round(novel / len(probs), 4)}


def cap_pool(pool, cap, seed):
    """Stratified by (skill, level), proportional to the pool's composition, largest remainder, uniform
    random within each stratum, deterministic given the seed. Older traces compete on equal terms."""
    if len(pool) <= cap:
        return list(pool), False
    strata = grouped(pool, lambda r: (r["skill"], r["level"]))
    exact = {k: cap * len(v) / len(pool) for k, v in strata.items()}
    take = {k: int(x) for k, x in exact.items()}
    for k in sorted(strata, key=lambda k: (-(exact[k] - take[k]), k))[:cap - sum(take.values())]:
        take[k] += 1
    r, out = random.Random(f"cap/{seed}"), []
    for k in sorted(strata):
        out += r.sample(sorted(strata[k], key=lambda x: (x["id"], x["text"])), take[k])
    return out, True


def composition(rows):
    c = lambda key: {str(k): len(v) for k, v in sorted(grouped(rows, key).items())}
    return {"by_skill_level": c(lambda r: f"{r['skill']}/{r['level']}"), "by_origin_cycle": c(lambda r: r["origin"])}


# ---------------------------------------------------------------- evaluation

def run_eval(a, model, probs, path, verifier=None):
    """Greedy, one attempt. Returns rows and usage (None if the file already existed)."""
    if path.exists():
        return read(path), json.loads(path.with_suffix(".usage.json").read_text())
    texts, trunc, use = model.generate(probs, temp=0.0, seed=a.seed, batch=a.gen_batch, guard=a.guard)
    t0 = time.time()
    ok = [verifier(p, x) for p, x in zip(probs, texts)] if verifier else verify_many(probs, texts)
    use["verify_seconds"] = round(time.time() - t0, 1)
    rows = [{"id": p.id, "skill": p.skill, "level": p.level, "family": p.family, "ok": o and not tr,
             "fmt": format_ok(p, x) if not verifier else None, "truncated": tr, "text": x} for p, o, tr, x in zip(probs, ok, trunc, texts)]
    path.with_suffix(".usage.json").write_text(json.dumps(use))
    dump(path, rows)
    return rows, use


def scores(rows):
    """Rates by skill, by skill/level and by skill/family."""
    g = lambda key: {k: rate(v) for k, v in sorted(grouped(rows, key).items())}
    return {"all": rate(rows), "skill": g(lambda r: r["skill"]), "level": g(lambda r: f"{r['skill']}/{r['level']}"),
            "family": g(lambda r: f"{r['skill']}/{r['family']}")}


def item_key(r):
    # unseen ids repeat across families (unseen/algebra/1/0 exists once per family): pair on both
    return r["id"], r.get("family")


def paired(before, after):
    b = {item_key(r): int(r["ok"]) for r in before}
    return [int(r["ok"]) - b[item_key(r)] for r in after]


def gains(before, after):
    return {"pooled": bootstrap(paired(before, after)),
            **{s: bootstrap(paired(before, g)) for s, g in grouped(after, lambda r: r["skill"]).items()}}


def gate_decision(accepted_dev, cand_dev, min_drop):
    """Reject only if dev drops by more than min_drop AND the paired bootstrap 95% interval of the
    difference lies wholly below zero. A large-drop brake, not fine-grained acceptance."""
    mean, lo, hi = bootstrap(paired(accepted_dev, cand_dev))
    reject = mean < -min_drop and hi < 0
    return ("rollback" if reject else "accept"), {"candidate": rate(cand_dev), "accepted": rate(accepted_dev), "diff": [mean, lo, hi],
                                                   "min_drop": min_drop, "rule": "rollback if diff < -min_drop and the 95% interval's upper end < 0"}


def ratio_ci(ref, now, n=10000, seed=0):
    """now/ref score ratio on the same items, with a 95% paired bootstrap interval."""
    b = {item_key(r): int(r["ok"]) for r in ref}
    pairs = [(b[item_key(r)], int(r["ok"])) for r in now]
    rr = random.Random(seed)
    f = lambda ps: (sum(q for _, q in ps) / max(1, sum(p for p, _ in ps)))
    m = sorted(f(rr.choices(pairs, k=len(pairs))) for _ in range(n))
    return [round(f(pairs), 4), round(m[int(0.025 * n)], 4), round(m[int(0.975 * n)], 4)]


# ---------------------------------------------------------------- loop

def base(a, d, sets):
    """Cycle 0 for every condition: base model on exam, unseen, dev, and anchors."""
    Model, out, model = a.backend.Model, {}, None
    for k in ("exam", "unseen", "dev", "anchors"):
        path = d / "base" / f"{k}.jsonl"
        if not path.exists() and model is None:
            model = Model(a.model)
        probs = anchors.load(a.n_anchor) if k == "anchors" else sets[k]
        path.parent.mkdir(parents=True, exist_ok=True)
        rows, use = run_eval(a, model, probs, path, anchors.verify if k == "anchors" else None)
        out[k] = rows
        if not logged(a, "eval_base", split=k):
            ledger.append(a.ledger, "eval_base", label=a.label, model=a.model, seed=a.seed, split=k, scores=scores(rows), usage=use,
                          **a.cost(use["seconds"] + use["verify_seconds"]))
    del model
    a.backend.free()
    print("base:", {k: scores(v)["skill"] for k, v in out.items()}, flush=True)
    return out


def logged(a, event, **match):
    if not a.ledger.exists():
        return False
    return any(r["event"] == event and r.get("seed") == a.seed and r.get("label") == a.label and all(r.get(k) == v for k, v in match.items())
               for r in map(json.loads, open(a.ledger)))


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def key(r):
    return (r["id"], r["text"])


def condition(a, d, cond, sets, b):
    Model = a.backend.Model
    held = {p.prompt for ps in sets.values() for p in ps} | {p.prompt for s in SKILLS for p in make_set("dev", s, a.n_headroom, seed0=100_000)}
    exclude, skeletons, pool, quarantined, prompts, prev_attempts = set(held), set(), [], [], {}, []
    acc = {"adapter": None, "cycle": 0, "dev": b["dev"], "exam": b["exam"], "unseen": b["unseen"]}
    accepted_hist, resumed = [(0, b["dev"], b["exam"])], []
    for t in range(1, a.cycles + 1):
        cd = d / cond / f"cycle_{t}"
        cd.mkdir(parents=True, exist_ok=True)
        use_path = cd / "usage.json"
        usage = json.loads(use_path.read_text()) if use_path.exists() else {}
        save_usage = lambda: use_path.write_text(json.dumps(usage))
        t0 = time.time()

        counts, fail = curriculum(a, cond, prev_attempts)
        probs, gen_stats = study_problems(a, t, counts, exclude, skeletons)
        check_disjoint(sets, probs)
        skeletons |= {skeleton(p.prompt) for p in probs}
        prompts.update({p.id: p.prompt for p in probs})

        if not (cd / "attempts.jsonl").exists():
            m = Model(a.model, acc["adapter"])
            flat = [p for p in probs for _ in range(a.n_samples)]
            texts, trunc, use = m.generate(flat, temp=SAMPLE_TEMP, seed=1000 * a.seed + t, batch=a.gen_batch, guard=a.guard)
            del m
            a.backend.free()
            t1 = time.time()
            ok = verify_many(flat, texts)
            use["verify_seconds"] = round(time.time() - t1, 1)
            dump(cd / "attempts.jsonl", [{"id": p.id, "skill": p.skill, "level": p.level, "family": p.family, "ok": o and not tr, "fmt": format_ok(p, x),
                                          "truncated": tr, "text": x} for p, o, tr, x in zip(flat, ok, trunc, texts)])
            usage["generation"] = use
            save_usage()
        rows = prev_attempts = read(cd / "attempts.jsonl")
        assert {r["id"] for r in rows} == {p.id for p in probs}, "saved attempts do not match the regenerated study problems"
        seen_texts = {" ".join(r["text"].split()) for r in pool + quarantined}
        kept = [{**r, "origin": t} for r in select(rows, per_problem=2, seed=t)]
        novelty = sum(" ".join(r["text"].split()) not in seen_texts for r in kept) / max(1, len(kept))
        train, bound = cap_pool(pool + kept, a.pool_cap, f"{a.seed}/{cond}/{t}")

        cand = cd / "adapter"
        if not cand.exists():
            tmp = cd / "adapter.partial"
            shutil.rmtree(tmp, ignore_errors=True)
            m = Model(a.model)
            info = m.train([(prompts[r["id"]], r["text"]) for r in train], tmp, seed=a.seed, guard=a.guard)
            (tmp / "train_log.json").write_text(json.dumps(info))
            tmp.rename(cand)
            del m
            a.backend.free()
            usage["training"] = {k: info[k] for k in ("seconds", "examples", "tokens_trained", "peak_memory_gb")}
            save_usage()

        # dev every cycle in both conditions; only C2 acts on it
        m = None if (cd / "dev.jsonl").exists() else Model(a.model, cand)
        dev_rows, usage["dev_eval"] = run_eval(a, m, sets["dev"], cd / "dev.jsonl")
        del m
        a.backend.free()
        save_usage()
        decision, gate = ("accept", None) if cond != "C2" else gate_decision(acc["dev"], dev_rows, a.gate_min_drop)

        if decision == "accept":
            pool += kept
            m = None if (cd / "exam.jsonl").exists() and (cd / "unseen.jsonl").exists() else Model(a.model, cand)
            for k in ("exam", "unseen"):
                acc[k], usage[f"{k}_eval"] = run_eval(a, m, sets[k], cd / f"{k}.jsonl")
            del m
            a.backend.free()
            save_usage()
            acc.update(adapter=cand, cycle=t, dev=dev_rows)
            accepted_hist.append((t, dev_rows, acc["exam"]))
        else:
            quarantined += [{**r, "quarantined_cycle": t} for r in kept]
            dump(cd / "quarantined.jsonl", kept)

        state = {"cycle": t, "accepted_cycle": acc["cycle"], "decision": decision, "counts": {f"{s}/{L}": n for (s, L), n in sorted(counts.items())},
                 "study_ids": sha(sorted(p.id for p in probs)), "pool": sha(sorted(map(key, pool))), "quarantined": sha(sorted(map(key, quarantined))),
                 "train": sha(sorted(map(key, train))), "adapter_sha256": hashlib.sha256((cand / a.backend.ADAPTER_FILE).read_bytes()).hexdigest()}
        sp = cd / "state.json"
        if sp.exists():
            saved = json.loads(sp.read_text())
            if saved != state:
                raise RuntimeError(f"resume mismatch at {cond} cycle {t}: saved {saved} rebuilt {state}")
            resumed.append(t)
        if not logged(a, "cycle", condition=cond, cycle=t):
            ex, un = scores(acc["exam"]), scores(acc["unseen"])
            sec = {k: round(v["seconds"] + v.get("verify_seconds", 0), 1) for k, v in usage.items()}
            phase = {"generation": sec.get("generation", 0), "training": sec.get("training", 0),
                     "evaluation": round(sum(v for k, v in sec.items() if k.endswith("_eval")), 1)}
            c1 = [h for h in accepted_hist if h[0] <= 1][-1]  # the model accepted as of cycle 1 (base if cycle 1 was rejected)
            prev, peak = accepted_hist[-2] if len(accepted_hist) > 1 else accepted_hist[-1], max(accepted_hist[:-1] or accepted_hist, key=lambda h: rate(h[1]))
            retention = {"reference": f"dev score of the model accepted at cycle 1 (cycle_{c1[0]})", "dev_vs_cycle1": ratio_ci(c1[1], acc["dev"]),
                         "exam_vs_cycle1_descriptive": ratio_ci(c1[2], acc["exam"]),
                         "dev_change_from_previous_accepted": bootstrap(paired(prev[1], acc["dev"])) if decision == "accept" and len(accepted_hist) > 1 else None,
                         "dev_change_from_peak_accepted": bootstrap(paired(peak[1], acc["dev"])) if decision == "accept" and len(accepted_hist) > 1 else None}
            ledger.append(a.ledger, "cycle", label=a.label, model=a.model, seed=a.seed, condition=cond, cycle=t, decision=decision, gate=gate,
                          accepted_cycle=acc["cycle"], parent=f"cycle_{accepted_hist[-2][0] if decision == 'accept' and len(accepted_hist) > 1 else acc['cycle']}",
                          curriculum={"counts": state["counts"], "previous_failure_rate": fail, "floor": a.curriculum_floor if cond == "C2" else None}, generator=gen_stats,
                          study={"problems": len(probs), "attempts": len(rows), "pass_rate": rate(rows), "cells": cells(rows), "kept": len(kept),
                                 "trace_novelty_rate": round(novelty, 4)},
                          pool={"accepted_total": len(pool), "quarantined_total": len(quarantined), "quarantined_this_cycle": len(kept) if decision == "rollback" else 0,
                                "trained_on": len(train), "cap": a.pool_cap, "cap_bound": bound, "composition": composition(train)},
                          scores={"dev_candidate": scores(dev_rows), "exam": ex, "unseen": un},
                          gain={"exam_vs_base": gains(b["exam"], acc["exam"]), "unseen_vs_base": gains(b["unseen"], acc["unseen"]), "dev_vs_base": gains(b["dev"], acc["dev"])},
                          retention=retention, seconds=phase, gpu_hours={k: round(v / 3600, 4) for k, v in phase.items()},
                          usd_by_phase={k: round(v / 3600 * a.usd_per_hour, 4) for k, v in phase.items()},
                          tokens={"generated": sum(v.get("tokens_out", 0) for v in usage.values()), "prompt": sum(v.get("tokens_in", 0) for v in usage.values()),
                                  "trained": usage.get("training", {}).get("tokens_trained", 0)},
                          adapter_sha256=state["adapter_sha256"], wall_seconds=round(time.time() - t0, 1), state=state, **a.cost(time.time() - t0))
            print(f"{cond} cycle {t}: {decision}{' ' + str(gate['diff']) if gate else ''}; exam {ex['skill']} unseen {un['skill']}; "
                  f"trained {len(train)} of {len(pool) + (len(kept) if decision == 'rollback' else 0)}{' (cap bound)' if bound else ''}; {(time.time() - t0) / 60:.1f} min", flush=True)
        sp.write_text(json.dumps(state))
        a.project(a, t, cond)
        if a.interrupt_after == f"{cond}:{t}":
            raise Interrupted(f"deliberate interruption after {cond} cycle {t}")
    if resumed:
        print(f"{cond}: resumed cycles {resumed}; rebuilt state equals saved state", flush=True)
        if not logged(a, "resume_check", condition=cond, cycles=resumed):
            ledger.append(a.ledger, "resume_check", label=a.label, seed=a.seed, condition=cond, cycles=resumed, result="rebuilt state equals saved state", **a.cost(0))
    return acc


def final(a, d, sets, b, accepted):
    """C0 at the last cycle, then anchors for each condition's final accepted model."""
    Model = a.backend.Model
    cd = d / "C0" / f"cycle_{a.cycles}"
    cd.mkdir(parents=True, exist_ok=True)
    m = None if all((cd / f"{k}.jsonl").exists() for k in ("exam", "unseen", "dev")) else Model(a.model)
    out, secs = {}, 0
    for k in ("exam", "unseen", "dev"):
        rows, use = run_eval(a, m, sets[k], cd / f"{k}.jsonl")
        secs += use["seconds"] + use["verify_seconds"]
        out[k] = {"scores": scores(rows)["skill"], "identical_to_cycle0": [r["ok"] for r in rows] == [r["ok"] for r in b[k]]}
    del m
    a.backend.free()
    if not logged(a, "eval_c0_final"):
        ledger.append(a.ledger, "eval_c0_final", label=a.label, model=a.model, seed=a.seed, cycle=a.cycles, result=out, **a.cost(secs))
    for cond, acc in accepted.items():
        p = d / cond / "anchors_final.jsonl"
        m = None if p.exists() else Model(a.model, acc["adapter"])
        rows, use = run_eval(a, m, anchors.load(a.n_anchor), p, anchors.verify)
        del m
        a.backend.free()
        if not logged(a, "anchors_final", condition=cond):
            ledger.append(a.ledger, "anchors_final", label=a.label, seed=a.seed, condition=cond, accepted_cycle=acc["cycle"],
                          scores=scores(rows)["family"], base=scores(b["anchors"])["family"], gain=gains(b["anchors"], rows), usage=use,
                          **a.cost(use["seconds"] + use["verify_seconds"]))
        print(f"{cond} anchors: {scores(rows)['family']} (base {scores(b['anchors'])['family']})", flush=True)


def run(a, d):
    sets = eval_sets(a)
    check_disjoint(sets)
    if not logged(a, "disjointness"):
        ledger.append(a.ledger, "disjointness", label=a.label, seed=a.seed, result="passed",
                      sizes={k: len(v) for k, v in sets.items()}, sets_sha256={k: sha([p.prompt for p in v]) for k, v in sets.items()}, **a.cost(0))
    b = base(a, d, sets)
    accepted = {cond: condition(a, d, cond, sets, b) for cond in a.conditions}
    final(a, d, sets, b, accepted)
