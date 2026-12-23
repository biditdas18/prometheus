"""Pre-registered analysis of a main-run (or smoke) directory: python -m prometheus.analysis ROOT LABEL

ROOT is runs/<config>/<backend>; LABEL is the config's label. Reads the ledger and per-item files,
writes ROOT/analysis_<LABEL>.json and prints it. Nothing here feeds back into a run.

  C_t     score of the model accepted at cycle t on the sealed practised exam (pooled over skills)
  R_t     all-in cost of cycle t (generation + training + evaluation): dollars, GPU-hours, tokens
  eta_t   (C_t - C_{t-1}) / R_t; cumulative efficiency (C_t - C_0) / sum of R up to t
  transfer gap   exam gain minus unseen gain, both against the base model
Intervals: hierarchical bootstrap over seeds, then items; family-level bootstrap (families, then
items) for unseen transfer; leave-one-family-out transfer. Saturation forms are fit to cycles 1-5
of the seed-mean curve and scored on cycles 6-8.
"""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

B = 2000


def read(path):
    return [json.loads(l) for l in open(path)]


def load(root, label):
    led = [r for f in sorted(root.glob("ledger*.jsonl")) for r in read(f)]  # one ledger per pod in the main run
    runs = {}
    for d in sorted(root.glob(f"*/{label}_seed*")):
        seed = int(d.name.rsplit("seed", 1)[1])
        cyc = {}
        for r in led:
            if r["event"] == "cycle" and r.get("label") == label and r["seed"] == seed:
                cyc.setdefault(r["condition"], {})[r["cycle"]] = r

        def items(cond, t, split):
            if t == 0:
                return read(d / "base" / f"{split}.jsonl")
            acc = cyc[cond][t]["accepted_cycle"]
            return read(d / "base" / f"{split}.jsonl") if acc == 0 else read(d / cond / f"cycle_{acc}" / f"{split}.jsonl")

        runs[seed] = {"cycles": cyc, "items": items}
    return led, runs


def ok_vec(rows):
    return np.array([int(r["ok"]) for r in sorted(rows, key=lambda r: r["id"])])


def cost(r):
    return {"usd": sum(r["usd_by_phase"].values()), "gpu_hours": sum(r["gpu_hours"].values()), "tokens": r["tokens"]["generated"] + r["tokens"]["trained"]}


def curves(runs, cond):
    """Per seed: C_0..C_T on exam and unseen, and R_1..R_T."""
    out = {}
    for seed, run in runs.items():
        cyc = run["cycles"].get(cond, {})
        T = max(cyc, default=0)
        out[seed] = {"exam": [ok_vec(run["items"](cond, t, "exam")).mean() for t in range(T + 1)],
                     "unseen": [ok_vec(run["items"](cond, t, "unseen")).mean() for t in range(T + 1)],
                     "R": [cost(cyc[t]) for t in range(1, T + 1)]}
    return out


def efficiency(c, unit="usd"):
    C, R = c["exam"], [r[unit] for r in c["R"]]
    eta = [(C[t] - C[t - 1]) / R[t - 1] if R[t - 1] else None for t in range(1, len(C))]
    cum = [(C[t] - C[0]) / sum(R[:t]) if sum(R[:t]) else None for t in range(1, len(C))]
    return eta, cum


def hier_boot(runs, stat, seed=0):
    """stat(seed -> {cond, t, split -> item vector}) resampled by seed, then by item within seed."""
    r = np.random.default_rng(seed)
    seeds = list(runs)
    draws = []
    for _ in range(B):
        pick = r.choice(seeds, len(seeds))
        draws.append(stat([(s, r) for s in pick]))
    draws = [x for x in draws if x is not None and math.isfinite(x)]
    return [round(float(np.percentile(draws, q)), 4) for q in (2.5, 97.5)] if draws else None


def gain_boot(runs, cond, t, split):
    """Mean over seeds of (score at t - base), items resampled within seed (paired)."""
    vec = {s: (ok_vec(runs[s]["items"](cond, t, split)), ok_vec(runs[s]["items"](cond, 0, split))) for s in runs}

    def stat(picks):
        vals = []
        for s, rng in picks:
            a, b = vec[s]
            idx = rng.integers(0, len(a), len(a))
            vals.append((a[idx] - b[idx]).mean())
        return float(np.mean(vals))
    point = float(np.mean([(a - b).mean() for a, b in vec.values()]))
    return [round(point, 4), *(hier_boot(runs, stat) or [None, None])]


def family_boot(runs, cond, t, seed=0):
    """Unseen gain with families resampled, then items within family; plus leave-one-family-out."""
    rows = {s: ({r["id"]: r for r in runs[s]["items"](cond, t, "unseen")}, {r["id"]: r for r in runs[s]["items"](cond, 0, "unseen")}) for s in runs}
    fam = {}
    for s, (a, b) in rows.items():
        for i, r in a.items():
            fam.setdefault(f"{r['skill']}/{r['family']}", []).append(int(r["ok"]) - int(b[i]["ok"]))
    names = sorted(fam)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        vals = []
        for f in rng.choice(names, len(names)):
            v = np.array(fam[f])
            vals.append(v[rng.integers(0, len(v), len(v))].mean())
        draws.append(np.mean(vals))
    point = float(np.mean([np.mean(fam[f]) for f in names]))
    lofo = {f: round(float(np.mean([np.mean(fam[g]) for g in names if g != f])), 4) for f in names}
    return {"mean_of_family_gains": round(point, 4), "family_bootstrap_95": [round(float(np.percentile(draws, q)), 4) for q in (2.5, 97.5)],
            "per_family": {f: round(float(np.mean(fam[f])), 4) for f in names}, "leave_one_family_out": lofo,
            "lofo_range": [min(lofo.values()), max(lofo.values())] if lofo else None}


# ---------------------------------------------------------------- saturation forms

FORMS = {
    "exponential": lambda t, c: 1 - np.exp(-c * t),          # C = a + b * (1 - e^{-ct})
    "power_law": lambda t, c: 1 - np.power(t, -c),             # C = a + b * (1 - t^{-c})
    "logistic": lambda t, c: 1 / (1 + np.exp(-c[0] * (t - c[1]))),  # C = a + b / (1 + e^{-r(t - t0)})
}
GRID = {"exponential": np.linspace(0.02, 5, 400), "power_law": np.linspace(0.02, 5, 400),
        "logistic": [(r, t0) for r in np.linspace(0.1, 5, 60) for t0 in np.linspace(-2, 8, 60)]}


def fit(t, y, form):
    """Least squares: grid over the nonlinear parameter(s), linear solve for a and b."""
    best = None
    for c in GRID[form]:
        X = np.column_stack([np.ones_like(t), FORMS[form](t, c)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ coef - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, c, coef)
    return best


def saturation(curve, fit_t=(1, 5), test_t=(6, 8)):
    y = np.array(curve, dtype=float)
    tf = np.arange(fit_t[0], min(fit_t[1], len(y) - 1) + 1, dtype=float)
    tt = np.arange(test_t[0], min(test_t[1], len(y) - 1) + 1, dtype=float)
    if len(tf) < 3:
        return {"note": "fewer than 3 fitting cycles"}
    out = {}
    for form in FORMS:
        sse, c, coef = fit(tf, y[tf.astype(int)], form)
        pred = lambda ts: coef[0] + coef[1] * FORMS[form](ts, c)
        out[form] = {"params": {"a": round(float(coef[0]), 4), "b": round(float(coef[1]), 4), "c": np.round(np.atleast_1d(c), 4).tolist()},
                     "fit_rmse": round(math.sqrt(sse / len(tf)), 4),
                     "nonlinear_parameter_at_grid_edge": bool(np.any(np.isin(np.atleast_1d(c), [np.min(GRID[form]), np.max(GRID[form])]))) if form != "logistic" else None,
                     "test_rmse": round(float(np.sqrt(((pred(tt) - y[tt.astype(int)]) ** 2).mean())), 4) if len(tt) else None,
                     "test_predictions": np.round(pred(tt), 4).tolist()}
    return out


# ---------------------------------------------------------------- report

def report(root, label, conds=("C2", "C4"), threshold=0.20):
    led, runs = load(Path(root), label)
    rep = {"label": label, "seeds": sorted(runs), "conditions": {}}
    for cond in conds:
        cv = curves(runs, cond)
        if not cv or not any(c["R"] for c in cv.values()):
            continue
        T = min(len(c["R"]) for c in cv.values())
        mean = lambda key: [float(np.mean([c[key][t] for c in cv.values()])) for t in range(T + 1)]
        eff = {s: {u: efficiency(c, u) for u in ("usd", "gpu_hours", "tokens")} for s, c in cv.items()}
        cyc = {s: runs[s]["cycles"][cond] for s in runs}
        rep["conditions"][cond] = {
            "C_exam_mean": [round(x, 4) for x in mean("exam")], "C_unseen_mean": [round(x, 4) for x in mean("unseen")],
            "R_usd_per_cycle_mean": [round(float(np.mean([c["R"][t]["usd"] for c in cv.values()])), 4) for t in range(T)],
            "eta_usd_per_seed": {s: [None if x is None else round(x, 4) for x in e["usd"][0]] for s, e in eff.items()},
            "cumulative_efficiency": {u: {s: [None if x is None else round(x, 4) for x in e[u][1]] for s, e in eff.items()} for u in ("usd", "gpu_hours", "tokens")},
            "exam_gain_final": gain_boot(runs, cond, T, "exam"), "unseen_gain_final": gain_boot(runs, cond, T, "unseen"),
            "transfer_gap_final": round(float(np.mean([c["exam"][T] - c["exam"][0] - (c["unseen"][T] - c["unseen"][0]) for c in cv.values()])), 4),
            "unseen_families_final": family_boot(runs, cond, T),
            "decisions": {s: [cyc[s][t]["decision"] for t in sorted(cyc[s])] for s in cyc},
            "retention_dev_vs_cycle1": {s: {t: cyc[s][t]["retention"]["dev_vs_cycle1"] for t in (4, 8) if t in cyc[s]} for s in cyc},
            "saturation_fit_1_5_test_6_8": saturation(mean("exam")),
        }
    c2, c4 = rep["conditions"].get("C2"), rep["conditions"].get("C4")
    if c2 and c4:
        f = lambda c: float(np.mean([v[-1] for v in c["cumulative_efficiency"]["usd"].values() if v and v[-1] is not None] or [float("nan")]))
        ratio = f(c2) / f(c4) - 1 if f(c4) else None
        ret = [v[t][0] for v in c2["retention_dev_vs_cycle1"].values() for t in v]
        rep["thresholds"] = {
            "efficiency_gain_C2_over_C4_cumulative_usd": None if ratio is None or not math.isfinite(ratio) else round(ratio, 4),
            "efficiency_threshold_met": None if ratio is None or not math.isfinite(ratio) else ratio >= threshold,
            "retention_min_C2_dev_cycles_4_8": min(ret) if ret else None, "retention_threshold_met": (min(ret) >= 0.95) if ret else None,
            "unseen_gain_C2_ci_excludes_zero_positive": (c2["unseen_gain_final"][1] or 0) > 0,
            "note": "single seed: intervals cover items only" if len(runs) == 1 else "intervals: seeds then items",
        }
    return rep


# ---------------------------------------------------------------- ledger-only analysis (all seeds)
# Used when per-item files are not on hand: everything below comes from the per-seed ledgers.
# Seed intervals are t-intervals over seeds (exam items are the same in every seed, so item noise is
# not averaged away by seeds). "combined" adds a per-item standard error, taken from each seed's
# item bootstrap or the binomial formula, without dividing it by the number of seeds: conservative.

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def seed_ci(vals, item_se=0.0):
    v = np.array(vals, dtype=float)
    m, n = float(v.mean()), len(v)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    h = T975.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else float("nan")
    hc = math.sqrt((T975.get(n - 1, 1.96) * sd / math.sqrt(n)) ** 2 + (1.96 * item_se) ** 2) if n > 1 else float("nan")
    r = lambda x: round(x, 4)
    return {"mean": r(m), "seed_sd": r(sd), "seed_95": [r(m - h), r(m + h)], "combined_95": [r(m - hc), r(m + hc)], "per_seed": [r(x) for x in v]}


def item_se(ci):
    return (ci[2] - ci[1]) / (2 * 1.96)


def load_ledgers(paths):
    runs = {}
    for f in paths:
        rows = [json.loads(l) for l in open(f)]
        seed = next(r["seed"] for r in rows if r["event"] == "cycle")
        base = {r["split"]: r["scores"] for r in rows if r["event"] == "eval_base"}
        cyc = {}
        for r in rows:
            if r["event"] == "cycle":
                cyc.setdefault(r["condition"], {})[r["cycle"]] = r
        runs[seed] = {"base": base, "cycles": cyc, "rows": rows}
    return runs


def from_ledgers(paths, billed_main=None, threshold=0.20):
    runs = load_ledgers(paths)
    seeds = sorted(runs)
    conds = sorted({c for r in runs.values() for c in r["cycles"]})
    T = min(max(r["cycles"][c]) for r in runs.values() for c in conds)
    runner_total = sum(next(x["usd_cumulative"] for x in reversed(r["rows"]) if x["event"] == "session_end") for r in runs.values())
    k = billed_main / runner_total if billed_main else 1.0
    overhead = {s: sum(x.get("usd", 0) for x in r["rows"] if x["event"] in ("headroom", "eval_base", "preflight")) for s, r in runs.items()}
    out = {"seeds": seeds, "cycles": T, "runner_usd_total": round(runner_total, 2), "billed_main_usd": billed_main, "billed_over_runner": round(k, 4),
           "cost_note": "cycle cost = runner wall-clock cost of the cycle x billed/runner; base evaluation and headroom split equally between conditions; final C0 and anchors excluded",
           "conditions": {}}
    curves = {}
    for c in conds:
        C = {s: [runs[s]["base"]["exam"]["all"]] + [runs[s]["cycles"][c][t]["scores"]["exam"]["all"] for t in range(1, T + 1)] for s in seeds}
        U = {s: [runs[s]["base"]["unseen"]["all"]] + [runs[s]["cycles"][c][t]["scores"]["unseen"]["all"] for t in range(1, T + 1)] for s in seeds}
        R = {s: [k * runs[s]["cycles"][c][t]["usd"] for t in range(1, T + 1)] for s in seeds}
        G = {s: [runs[s]["cycles"][c][t]["gpu_hours"] for t in range(1, T + 1)] for s in seeds}
        G = {s: [sum(g.values()) for g in v] for s, v in G.items()}
        cum = {s: list(np.cumsum([k * overhead[s] / len(conds)] + R[s])) for s in seeds}
        curves[c] = (C, U, cum)
        n_exam = 8 * runs[seeds[0]]["rows"][0]["config"]["main"]["n_exam"]
        eta = {s: [(C[s][t] - C[s][t - 1]) / R[s][t - 1] for t in range(1, T + 1)] for s in seeds}
        eta_gpu = {s: [(C[s][t] - C[s][t - 1]) / G[s][t - 1] for t in range(1, T + 1)] for s in seeds}
        cumeff = {s: [(C[s][t] - C[s][0]) / sum(R[s][:t]) for t in range(1, T + 1)] for s in seeds}
        TOK = {s: [sum(runs[s]["cycles"][c][t]["tokens"].values()) / 1e6 for t in range(1, T + 1)] for s in seeds}
        TR = {s: [k * runs[s]["cycles"][c][t]["usd_by_phase"]["training"] for t in range(1, T + 1)] for s in seeds}
        eta_tok = {s: [(C[s][t] - C[s][t - 1]) / TOK[s][t - 1] for t in range(1, T + 1)] for s in seeds}
        eta_train = {s: [(C[s][t] - C[s][t - 1]) / TR[s][t - 1] for t in range(1, T + 1)] for s in seeds}
        last = lambda s, key: runs[s]["cycles"][c][T]["gain"][key]["pooled"]
        # the ledger's unseen gains paired items by id alone, and unseen ids repeat across families
        # (fixed in loop.item_key after the main run): unseen gains here are score differences
        n_un = 64 * runs[seeds[0]]["rows"][0]["config"]["main"]["n_unseen"]
        un_skill = lambda s, sk: runs[s]["cycles"][c][T]["scores"]["unseen"]["skill"][sk] - runs[s]["base"]["unseen"]["skill"][sk]
        bin_se = lambda p, n: math.sqrt(2 * p * (1 - p) / n)  # unpaired, conservative
        fams = sorted(runs[seeds[0]]["base"]["unseen"]["family"])
        famgain = {f: [runs[s]["cycles"][c][T]["scores"]["unseen"]["family"][f] - runs[s]["base"]["unseen"]["family"][f] for s in seeds] for f in fams}
        rng = np.random.default_rng(0)
        g = np.array([famgain[f] for f in fams])  # families x seeds
        boots = {}
        for name, idx in (("all", range(len(fams))), ("algebra", [i for i, f in enumerate(fams) if f.startswith("algebra")]), ("code", [i for i, f in enumerate(fams) if f.startswith("code")])):
            idx = list(idx)
            draws = [g[np.ix_(rng.choice(idx, len(idx)), rng.integers(0, len(seeds), len(seeds)))].mean() for _ in range(B)]
            boots[name] = {"mean": round(float(g[idx].mean()), 4), "family_and_seed_bootstrap_95": [round(float(np.percentile(draws, q)), 4) for q in (2.5, 97.5)]}
        lofo = {f: round(float(np.delete(g, i, axis=0).mean()), 4) for i, f in enumerate(fams)}
        gates = [runs[s]["cycles"][c][t]["gate"] for s in seeds for t in range(1, T + 1) if runs[s]["cycles"][c][t]["gate"]]
        anchors = {s: next(x for x in runs[s]["rows"] if x["event"] == "anchors_final" and x["condition"] == c) for s in seeds}
        out["conditions"][c] = {
            "C_exam": [seed_ci([C[s][t] for s in seeds], math.sqrt(C[seeds[0]][t] * (1 - C[seeds[0]][t]) / n_exam)) for t in range(T + 1)],
            "C_exam_by_level": {lv: [seed_ci([runs[s]["base"]["exam"]["level"][lv] for s in seeds] if t == 0 else [runs[s]["cycles"][c][t]["scores"]["exam"]["level"][lv] for s in seeds]) for t in range(T + 1)]
                                for lv in sorted(runs[seeds[0]]["base"]["exam"]["level"])},
            "C_exam_by_skill_final": {sk: seed_ci([runs[s]["cycles"][c][T]["scores"]["exam"]["skill"][sk] for s in seeds]) for sk in ("algebra", "code")},
            "C_unseen": [seed_ci([U[s][t] for s in seeds], math.sqrt(U[seeds[0]][t] * (1 - U[seeds[0]][t]) / n_un)) for t in range(T + 1)],
            "eta_usd": [seed_ci([eta[s][t] for s in seeds]) for t in range(T)],
            "eta_gpu_hour": [seed_ci([eta_gpu[s][t] for s in seeds]) for t in range(T)],
            "eta_million_tokens": [seed_ci([eta_tok[s][t] for s in seeds]) for t in range(T)],
            "eta_train_only_usd": [seed_ci([eta_train[s][t] for s in seeds]) for t in range(T)],
            "cumulative_efficiency_usd": [seed_ci([cumeff[s][t] for s in seeds]) for t in range(T)],
            "cumulative_usd": [seed_ci([cum[s][t] for s in seeds]) for t in range(T + 1)],
            "cycle_usd": seed_ci([sum(R[s]) / T for s in seeds]),
            "exam_gain_final": seed_ci([last(s, "exam_vs_base")[0] for s in seeds], float(np.mean([item_se(last(s, "exam_vs_base")) for s in seeds]))),
            "unseen_gain_final": seed_ci([U[s][T] - U[s][0] for s in seeds], bin_se(U[seeds[0]][0], n_un)),
            "unseen_gain_final_by_skill": {sk: seed_ci([un_skill(s, sk) for s in seeds], bin_se(runs[seeds[0]]["base"]["unseen"]["skill"][sk], n_un // 2)) for sk in ("algebra", "code")},
            "transfer_gap_final": seed_ci([(C[s][T] - C[s][0]) - (U[s][T] - U[s][0]) for s in seeds]),
            "unseen_family_gain_final": {f: seed_ci(v) for f, v in famgain.items()},
            "unseen_family_bootstrap": boots, "leave_one_family_out": lofo, "lofo_range": [min(lofo.values()), max(lofo.values())],
            "retention_dev_vs_cycle1": {t: seed_ci([runs[s]["cycles"][c][t]["retention"]["dev_vs_cycle1"][0] for s in seeds]) for t in (4, 8)},
            "retention_exam_vs_cycle1_descriptive": {t: seed_ci([runs[s]["cycles"][c][t]["retention"]["exam_vs_cycle1_descriptive"][0] for s in seeds]) for t in (4, 8)},
            "dev_change_from_previous_accepted": [seed_ci([runs[s]["cycles"][c][t]["retention"]["dev_change_from_previous_accepted"][0] for s in seeds]) for t in range(2, T + 1)],
            "dev_change_from_peak_accepted": [seed_ci([runs[s]["cycles"][c][t]["retention"]["dev_change_from_peak_accepted"][0] for s in seeds]) for t in range(2, T + 1)],
            "anchors_gain": {sk: seed_ci([anchors[s]["gain"][sk][0] for s in seeds], float(np.mean([item_se(anchors[s]["gain"][sk]) for s in seeds]))) for sk in ("pooled", "algebra", "code")},
            "anchors_base": runs[seeds[0]]["rows"] and next(x for x in runs[seeds[0]]["rows"] if x["event"] == "anchors_final")["base"],
            "decisions": {s: [runs[s]["cycles"][c][t]["decision"] for t in range(1, T + 1)] for s in seeds},
            "gate": None if not gates else {"cycles": len(gates), "rollbacks": sum(r["decision"] == "rollback" for s in seeds for r in runs[s]["cycles"][c].values()),
                                             "min_diff": min(x["diff"][0] for x in gates), "diffs_below_minus_2pts": sum(x["diff"][0] < -0.02 for x in gates),
                                             "intervals_wholly_below_zero": sum(x["diff"][2] < 0 for x in gates),
                                             "median_interval_halfwidth": round(float(np.median([(x["diff"][2] - x["diff"][1]) / 2 for x in gates])), 4)},
            "saturation_seed_mean": saturation([float(np.mean([C[s][t] for s in seeds])) for t in range(T + 1)]),
            "saturation_per_seed_best_test_form": {s: min((v for v in saturation(C[s]).items()), key=lambda kv: kv[1]["test_rmse"])[0] for s in seeds},
            "pool_cap_bound_from_cycle": {s: next((t for t in range(1, T + 1) if runs[s]["cycles"][c][t]["pool"]["cap_bound"]), None) for s in seeds},
            "study_pass_rate": [seed_ci([runs[s]["cycles"][c][t]["study"]["pass_rate"] for s in seeds]) for t in range(1, T + 1)],
        }
    if "C2" in conds and "C4" in conds:
        d = lambda f: seed_ci([f(s, "C2") - f(s, "C4") for s in seeds])
        e2 = [(curves["C2"][0][s][T] - curves["C2"][0][s][0]) / (curves["C2"][2][s][T] - curves["C2"][2][s][0]) for s in seeds]
        e4 = [(curves["C4"][0][s][T] - curves["C4"][0][s][0]) / (curves["C4"][2][s][T] - curves["C4"][2][s][0]) for s in seeds]
        out["C2_minus_C4"] = {
            "exam_final": d(lambda s, c: curves[c][0][s][T]), "unseen_final": d(lambda s, c: curves[c][1][s][T]),
            "exam_by_cycle": [d(lambda s, c, t=t: curves[c][0][s][t]) for t in range(1, T + 1)],
            "cumulative_usd_final": d(lambda s, c: curves[c][2][s][T]),
            "cumulative_efficiency_ratio_minus_1": seed_ci([a / b - 1 for a, b in zip(e2, e4)]),
            "threshold_20pct_met": bool(np.mean(e2) / np.mean(e4) - 1 >= threshold),
            "seeds_C2_ahead_exam_final": sum(curves["C2"][0][s][T] > curves["C4"][0][s][T] for s in seeds),
            "seeds_tied_exam_final": sum(curves["C2"][0][s][T] == curves["C4"][0][s][T] for s in seeds),
        }
    return out


# ---------------------------------------------------------------- item-level analysis (all seeds)
# Pre-registered hierarchical bootstrap. Every seed sees the same evaluation items, so seeds and items
# are crossed: each draw resamples seeds with replacement and one common set of items (unseen: families
# within each skill, then items within each family), and applies the item draw to every resampled seed.

def item_matrix(files, keys=None):
    """files: one jsonl per seed. Returns keys and a seeds x items 0/1 array, paired on (id, family)."""
    rows = [{(r["id"], r.get("family")): int(r["ok"]) for r in map(json.loads, open(f))} for f in files]
    keys = keys or sorted(rows[0])
    assert all(set(r) == set(keys) for r in rows), "item sets differ across seeds"
    return keys, np.array([[r[k] for k in keys] for r in rows], dtype=float)


def from_items(item_root, ledger_paths, billed_main, B=2000, seed=0):
    runs = load_ledgers(ledger_paths)
    seeds = sorted(runs)
    T = 8
    item_root = Path(item_root)
    d = lambda s: item_root / f"seed{s}/runs/main/torch/Qwen2.5-1.5B-Instruct/main_seed{s}"
    runner_total = sum(next(x["usd_cumulative"] for x in reversed(r["rows"]) if x["event"] == "session_end") for r in runs.values())
    k = billed_main / runner_total
    M, keys = {}, {}
    for split in ("exam", "dev", "unseen"):
        keys[split], base = item_matrix([d(s) / "base" / f"{split}.jsonl" for s in seeds])
        for c in ("C2", "C4"):
            M[c, split] = [base] + [item_matrix([d(s) / c / f"cycle_{t}" / f"{split}.jsonl" for s in seeds], keys[split])[1] for t in range(1, T + 1)]
    ka, abase = item_matrix([d(s) / "base" / "anchors.jsonl" for s in seeds])
    anc = {c: item_matrix([Path(str(d(s)).replace("item_files", "ledgers_logs")) / c / "anchors_final.jsonl" for s in seeds], ka)[1] for c in ("C2", "C4")}
    # the item files must reproduce the ledger's scores exactly
    for c in ("C2", "C4"):
        for split in ("exam", "dev", "unseen"):
            for t in range(1, T + 1):
                led = np.array([runs[s]["cycles"][c][t]["scores"]["dev_candidate" if split == "dev" else split]["all"] for s in seeds])
                assert np.allclose(M[c, split][t].mean(1), led, atol=6e-5), (c, split, t)
    R = {c: np.array([[k * runs[s]["cycles"][c][t]["usd"] for t in range(1, T + 1)] for s in seeds]) for c in ("C2", "C4")}
    over = np.array([k * sum(x.get("usd", 0) for x in runs[s]["rows"] if x["event"] in ("headroom", "eval_base", "preflight")) / 2 for s in seeds])

    fam = np.array([f"{a[0].split('/')[1]}/{a[1]}" for a in keys["unseen"]])
    fams = {sk: sorted({f for f in fam if f.startswith(sk)}) for sk in ("algebra", "code")}
    fidx = {f: np.where(fam == f)[0] for f in set(fam)}
    sk_of = {i: ("algebra" if f.startswith("algebra") else "code") for i, f in enumerate(fam)}

    def stats(si, ix):
        """All statistics for one draw: si = seed indices, ix = item indices per split (None = all)."""
        g = lambda c, split, t: M[c, split][t][si][:, ix[split]] if ix[split] is not None else M[c, split][t][si]
        out = {}
        for c in ("C2", "C4"):
            C = np.array([g(c, "exam", t).mean(1) for t in range(T + 1)])            # cycles x seeds
            U = np.array([g(c, "unseen", t).mean(1) for t in range(T + 1)])
            Dv = np.array([g(c, "dev", t).mean(1) for t in range(T + 1)])
            r = R[c][si].T                                                             # cycles x seeds
            cum = over[si] + r.sum(0)
            uix = ix["unseen"] if ix["unseen"] is not None else np.arange(len(fam))
            usk = lambda sk, t: M[c, "unseen"][t][si][:, uix[[sk_of[i] == sk for i in uix]]].mean(1)
            a0, a1 = abase[si], anc[c][si]
            aix = ix["anchors"] if ix["anchors"] is not None else np.arange(len(ka))
            out[c] = {"exam": C.mean(1), "unseen": U.mean(1), "dev": Dv.mean(1),
                      "eta": ((C[1:] - C[:-1]) / r).mean(1), "cumeff": ((C[1:] - C[0]) / np.cumsum(r, 0)).mean(1),
                      "exam_gain": (C[T] - C[0]).mean(), "unseen_gain": (U[T] - U[0]).mean(),
                      "unseen_gain_algebra": (usk("algebra", T) - usk("algebra", 0)).mean(), "unseen_gain_code": (usk("code", T) - usk("code", 0)).mean(),
                      "gap": ((C[T] - C[0]) - (U[T] - U[0])).mean(),
                      "ret_dev_4": (Dv[4] / Dv[1]).mean(), "ret_dev_8": (Dv[8] / Dv[1]).mean(),
                      "dev_change_from_peak_8": (Dv[8] - Dv[1:8].max(0)).mean(),
                      "anchor_gain": (a1[:, aix] - a0[:, aix]).mean(),
                      **{f"anchor_gain_{n}": (a1[:, aix][:, [ka[j][1] == n for j in aix]] - a0[:, aix][:, [ka[j][1] == n for j in aix]]).mean() for n in ("gsm8k", "mbpp")},
                      "_eff": (C[T] - C[0]) / (cum - over[si])}
        e2, e4 = out["C2"].pop("_eff"), out["C4"].pop("_eff")
        out["C2_minus_C4"] = {"exam": out["C2"]["exam"][1:] - out["C4"]["exam"][1:], "unseen_8": out["C2"]["unseen"][T] - out["C4"]["unseen"][T],
                              "efficiency_ratio_minus_1": (e2 / e4 - 1).mean(), "pooled_efficiency_ratio_minus_1": e2.mean() / e4.mean() - 1}
        return out

    n = {s: M["C2", s][0].shape[1] for s in ("exam", "dev")}
    point = stats(np.arange(len(seeds)), {"exam": None, "dev": None, "unseen": None, "anchors": None})
    rng = np.random.default_rng(seed)

    def unseen_draw(fam_level):
        if not fam_level:
            return rng.integers(0, len(fam), len(fam))
        return np.concatenate([rng.choice(fidx[f], len(fidx[f])) for sk in fams for f in rng.choice(fams[sk], len(fams[sk]))])

    designs = {"seed_only": lambda: (rng.integers(0, 5, 5), {"exam": None, "dev": None, "unseen": None, "anchors": None}),
               "item_only": lambda: (np.arange(5), {"exam": rng.integers(0, n["exam"], n["exam"]), "dev": rng.integers(0, n["dev"], n["dev"]),
                                                    "unseen": unseen_draw(False), "anchors": rng.integers(0, len(ka), len(ka))}),
               "seed_and_item": lambda: (rng.integers(0, 5, 5), {"exam": rng.integers(0, n["exam"], n["exam"]), "dev": rng.integers(0, n["dev"], n["dev"]),
                                                                 "unseen": unseen_draw(False), "anchors": rng.integers(0, len(ka), len(ka))}),
               "seed_family_item": lambda: (rng.integers(0, 5, 5), {"exam": rng.integers(0, n["exam"], n["exam"]), "dev": rng.integers(0, n["dev"], n["dev"]),
                                                                    "unseen": unseen_draw(True), "anchors": rng.integers(0, len(ka), len(ka))})}

    def flat(o, pre=""):
        for kk, v in o.items():
            if isinstance(v, dict):
                yield from flat(v, f"{pre}{kk}.")
            elif np.ndim(v):
                for j, x in enumerate(v):
                    yield f"{pre}{kk}[{j}]", float(x)
            else:
                yield pre + kk, float(v)

    pt = dict(flat(point))
    res = {"billed_main_usd": billed_main, "runner_usd_total": round(runner_total, 2), "billed_over_runner": round(k, 4), "B": B,
           "design": "crossed bootstrap: seeds with replacement, one common item draw per replicate applied to all seeds; seed_family_item also resamples unseen families within skill",
           "point": {kk: round(v, 4) for kk, v in pt.items()}, "ci95": {}}
    for name, draw in designs.items():
        reps = [dict(flat(stats(*draw()))) for _ in range(B)]
        res["ci95"][name] = {kk: [round(float(np.percentile([r[kk] for r in reps], 2.5)), 4), round(float(np.percentile([r[kk] for r in reps], 97.5)), 4)] for kk in pt}
    return res


if __name__ == "__main__" and sys.argv[1] == "--items":
    out = from_items(sys.argv[2], sys.argv[4:], billed_main=float(sys.argv[3]))
    print(json.dumps(out, indent=1))
    sys.exit()

if __name__ == "__main__" and sys.argv[1] == "--ledgers":
    billed = float(sys.argv[2])
    out = from_ledgers(sys.argv[3:], billed_main=billed)
    print(json.dumps(out, indent=1))
    sys.exit()

if __name__ == "__main__":
    root, label = Path(sys.argv[1]), sys.argv[2]
    out = report(root, label)
    (root / f"analysis_{label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
