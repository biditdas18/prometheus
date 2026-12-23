"""Single entry point: python -m prometheus.run --config configs/pilot.yaml --usd-per-hour 0.34

Runs each model and seed in the config in order, resumes from the last finished step, and exits by
itself when the work, the time limit, or the dollar cap is reached. The cap counts earlier sessions.
"""
import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import ledger, loop, pilot, sandbox


class BudgetExhausted(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--usd-per-hour", type=float, default=0.0, help="actual rental rate; 0 for hardware you are not renting")
    ap.add_argument("--max-hours", type=float, help="override the config's time limit for this session")
    ap.add_argument("--models", nargs="+", help="override the config's model list")
    ap.add_argument("--seeds", nargs="+", type=int, help="override the config's seed list (one seed per pod in the main run)")
    ap.add_argument("--interrupt-after", help="main run only: stop deliberately after this cycle, e.g. C2:3, to test resume")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    name = "mlx" if sys.platform == "darwin" else "torch"
    if name == "torch":
        import torch
        if not torch.cuda.is_available():
            sys.exit("No CUDA GPU visible. Stopping before doing any work.")
    print("sandbox self-test:", sandbox.selftest())
    backend = importlib.import_module(f".backend_{name}", __package__)

    root = Path("runs") / cfg["name"] / name
    # one pod per seed in the main run: per-seed files, so archives from all pods unpack into one tree without clashing
    sfx = f"_seed{args.seeds[0]}" if args.seeds and len(args.seeds) == 1 else ""
    led, clock = root / f"ledger{sfx}.jsonl", root / f"seconds_used{sfx}.json"
    root.mkdir(parents=True, exist_ok=True)
    ledger.verify(led)
    used = json.loads(clock.read_text()) if clock.exists() else {"seconds": 0.0, "usd": 0.0}
    t0, last = time.time(), [0.0]
    max_hours = args.max_hours or cfg["max_hours"]
    spent = lambda: used["usd"] + (time.time() - t0) / 3600 * args.usd_per_hour
    prior, project_cap = cfg.get("prior_usd", 0.0), cfg.get("project_cap_usd", float("inf"))

    def save():
        clock.write_text(json.dumps({"seconds": used["seconds"] + time.time() - t0, "usd": spent()}))

    def guard():
        if time.time() - last[0] > 30:
            last[0] = time.time()
            save()
        if spent() >= cfg["max_usd"]:
            raise BudgetExhausted(f"dollar cap ${cfg['max_usd']} reached")
        if prior + spent() >= project_cap:
            raise BudgetExhausted(f"project cap ${project_cap} reached (${prior} spent before this run)")
        if time.time() - t0 >= max_hours * 3600:
            raise BudgetExhausted(f"session limit {max_hours} h reached")

    watts = cfg["assumed_watts"][name]
    cost = lambda s: {"usd": round(s / 3600 * args.usd_per_hour, 4), "usd_cumulative": round(spent(), 4),
                      "energy_wh_assumed": round(watts * s / 3600, 2), "commit": ledger.git_commit()}
    ledger.append(led, "session_start", config=cfg, usd_per_hour=args.usd_per_hour, max_hours=max_hours, **backend.describe(), **cost(0))

    def project(a, t, cond):
        """After each finished cycle: stop cleanly if the rest of the run would break either cap."""
        walls = [r["wall_seconds"] for r in map(json.loads, open(led)) if r["event"] == "cycle" and r.get("seed") == a.seed]
        left = (a.cycles - t) + a.cycles * (len(a.conditions) - 1 - a.conditions.index(cond))
        need = (max(walls[-2:]) * left + 2 * sum(r["usage"]["seconds"] for r in map(json.loads, open(led)) if r["event"] == "eval_base" and r.get("seed") == a.seed)) / 3600 * args.usd_per_hour
        ledger.append(led, "projection", label=a.label, seed=a.seed, condition=cond, cycle=t, usd_spent=round(spent(), 4), usd_projected_remaining=round(need, 4),
                      run_cap=cfg["max_usd"], project_cap=project_cap, prior_usd=prior)
        if spent() + need > cfg["max_usd"] or prior + spent() + need > project_cap:
            raise BudgetExhausted(f"projected spend ${spent() + need:.2f} would exceed a cap; stopped after {cond} cycle {t}, state saved")

    status = "complete"
    try:
        if name == "torch":
            for m in (args.models or cfg["models"])[:1 if "main" in cfg else None]:
                guard()
                info = backend.preflight(m)
                ledger.append(led, "preflight", model=m, **info, **cost(info["seconds"]))
                print(f"worst-case training batch fits: {m} {info}", flush=True)
        for seed in args.seeds or cfg["seeds"]:
            if "main" in cfg:
                m = cfg["models"][0]
                a = SimpleNamespace(model=m, seed=seed, backend=backend, ledger=led, guard=guard, cost=cost, project=project, label=cfg["label"],
                                    usd_per_hour=args.usd_per_hour, interrupt_after=args.interrupt_after, **cfg["main"])
                d = root / m.split("/")[-1] / f"{cfg['label']}_seed{seed}"
                print(f"\n== headroom: {m}, seed {seed}", flush=True)
                guard()
                pilot.headroom(a, d)
                loop.run(a, d)
                continue
            for m in args.models or cfg["models"]:
                a = SimpleNamespace(model=m, seed=seed, backend=backend, ledger=led, guard=guard, cost=cost, **cfg["pilot"])
                d = root / m.split("/")[-1] / f"seed{seed}"
                for stage in (pilot.headroom, pilot.cycles):
                    print(f"\n== {stage.__name__}: {m}, seed {seed}", flush=True)
                    guard()
                    stage(a, d)
    except BudgetExhausted as e:
        status = f"stopped: {e}"
    except loop.Interrupted as e:
        status = f"stopped: {e}"
    except KeyboardInterrupt:
        status = "stopped: interrupted"
    except Exception:
        status = "failed"
        traceback.print_exc()
    save()
    ledger.append(led, "session_end", status=status, seconds=round(time.time() - t0), **cost(time.time() - t0))
    print(f"\n{status}; this session {(time.time() - t0) / 3600:.2f} h, total spend ${spent():.2f} of ${cfg['max_usd']}. Ledger: {led}")
    # 0 complete, 1 failed, 2 stopped by a cap or time limit, 3 deliberate interruption: scripts must not read a stop as success
    sys.exit(0 if status == "complete" else 1 if status == "failed" else 3 if "deliberate interruption" in status else 2)


if __name__ == "__main__":
    main()
