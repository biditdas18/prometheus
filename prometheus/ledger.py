"""Append-only, hash-chained JSONL ledger. Each line commits to the one before it."""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _digest(prev, body):
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True)).encode()).hexdigest()


def verify(path):
    """Return the last hash; raise if any line was edited, reordered or removed mid-file."""
    prev = "0" * 64
    if Path(path).exists():
        for n, line in enumerate(open(path), 1):
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec["prev"] != prev or _digest(prev, rec) != h:
                raise ValueError(f"ledger chain broken at {path}:{n}")
            prev = h
    return prev


def append(path, event, **fields):
    prev = verify(path)
    # round-trip first so the hash covers exactly what a reader will parse back
    body = json.loads(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "event": event, "prev": prev, **fields}))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({**body, "hash": _digest(prev, body)}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def git_commit():
    out = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    return out("rev-parse", "HEAD") + ("+dirty" if out("status", "--porcelain", "--", "prometheus") else "")
