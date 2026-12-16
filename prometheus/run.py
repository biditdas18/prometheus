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

from . import ledger, pilot, sandbox


class BudgetExhausted(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--usd-per-hour", type=float, default=0.0, help="actual rental rate; 0 for hardware you are not renting")
    ap.add_argument("--max-hours", type=float, help="override the config's time limit for this session")
    ap.add_argument("--models", nargs="+", help="override the config's model list")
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
    led, clock = root / "ledger.jsonl", root / "seconds_used.json"
    root.mkdir(parents=True, exist_ok=True)
    ledger.verify(led)
    used = json.loads(clock.read_text()) if clock.exists() else {"seconds": 0.0, "usd": 0.0}
    t0, last = time.time(), [0.0]
    max_hours = args.max_hours or cfg["max_hours"]
    spent = lambda: used["usd"] + (time.time() - t0) / 3600 * args.usd_per_hour

    def save():
        clock.write_text(json.dumps({"seconds": used["seconds"] + time.time() - t0, "usd": spent()}))

    def guard():
        if time.time() - last[0] > 30:
            last[0] = time.time()
            save()
        if spent() >= cfg["max_usd"]:
            raise BudgetExhausted(f"dollar cap ${cfg['max_usd']} reached")
        if time.time() - t0 >= max_hours * 3600:
            raise BudgetExhausted(f"session limit {max_hours} h reached")

    watts = cfg["assumed_watts"][name]
    cost = lambda s: {"usd": round(s / 3600 * args.usd_per_hour, 4), "usd_cumulative": round(spent(), 4),
                      "energy_wh_assumed": round(watts * s / 3600, 2), "commit": ledger.git_commit()}
    ledger.append(led, "session_start", config=cfg, usd_per_hour=args.usd_per_hour, max_hours=max_hours, **backend.describe(), **cost(0))

    status = "complete"
    try:
        if name == "torch":
            for m in args.models or cfg["models"]:
                guard()
                info = backend.preflight(m)
                ledger.append(led, "preflight", model=m, **info, **cost(info["seconds"]))
                print(f"worst-case training batch fits: {m} {info}", flush=True)
        for seed in cfg["seeds"]:
            for m in args.models or cfg["models"]:
                a = SimpleNamespace(model=m, seed=seed, backend=backend, ledger=led, guard=guard, cost=cost, **cfg["pilot"])
                d = root / m.split("/")[-1] / f"seed{seed}"
                for stage in (pilot.headroom, pilot.cycles):
                    print(f"\n== {stage.__name__}: {m}, seed {seed}", flush=True)
                    guard()
                    stage(a, d)
    except BudgetExhausted as e:
        status = f"stopped: {e}"
    except KeyboardInterrupt:
        status = "stopped: interrupted"
    except Exception:
        status = "failed"
        traceback.print_exc()
    save()
    ledger.append(led, "session_end", status=status, seconds=round(time.time() - t0), **cost(time.time() - t0))
    print(f"\n{status}; this session {(time.time() - t0) / 3600:.2f} h, total spend ${spent():.2f} of ${cfg['max_usd']}. Ledger: {led}")
    sys.exit(status == "failed")


if __name__ == "__main__":
    main()
