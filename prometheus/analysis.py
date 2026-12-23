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


if __name__ == "__main__":
    root, label = Path(sys.argv[1]), sys.argv[2]
    out = report(root, label)
    (root / f"analysis_{label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
