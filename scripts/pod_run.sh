#!/bin/sh
# One pod, one run: sh scripts/pod_run.sh CONFIG RATE [SEED]
#   smoke:  sh scripts/pod_run.sh smoke8 0.89        (includes one deliberate interruption and resume)
#   main:   sh scripts/pod_run.sh main 0.89 3        (one seed per pod)
# RATE is the pod's real hourly price. Set HF_TOKEN beforehand if you have one. The model is fetched
# once; every later step runs offline with Hub kernels off, so parallel pods cannot rate-limit each other.
# Archive scope: the whole run folder (ledger, sampled attempts, adapter weights, evaluations) and the
# log, with a SHA-256 manifest, reopened and checked on the pod before you download it.
# ARCHIVE_OK is printed only for a complete run. Anything else prints ARCHIVE_PARTIAL and exits non-zero.
# The pod is NOT stopped here: download the archive, check its hash on the Mac, then terminate the pod.
set -eu
CFG=${1:?config name}; RATE=${2:?usd per hour}; SEED=${3:-}
field() { python -c "import yaml; print(yaml.safe_load(open('configs/$CFG.yaml'))['$1'])"; }
NAME=$(field name); LABEL=$(field label)
TAG=$NAME${SEED:+_seed$SEED}
LOG=runs/$TAG.log
mkdir -p runs
export HF_HOME=${HF_HOME:-/workspace/hf} USE_HUB_KERNELS=NO
pip install -q -r requirements-cuda.txt
python -c "import jinja2; v = tuple(map(int, jinja2.__version__.split('.')[:3])); assert v >= (3, 1, 6), jinja2.__version__"
python -c "import yaml; from huggingface_hub import snapshot_download; [snapshot_download(m) for m in yaml.safe_load(open('configs/$CFG.yaml'))['models']]"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pytest -q

rc=1
run() {  # no pipe, so the exit code is the runner's: 0 complete, 1 failed, 2 cap or time stop, 3 deliberate interruption
  set +e
  python -m prometheus.run --config "configs/$CFG.yaml" --usd-per-hour "$RATE" ${SEED:+--seeds $SEED} "$@" >> "$LOG" 2>&1
  rc=$?
  set -e
  echo "runner exit $rc" | tee -a "$LOG"
}
if [ "$CFG" = smoke8 ]; then
  run --interrupt-after C2:3
  if [ "$rc" = 3 ]; then run; else echo "expected the deliberate interruption (exit 3), got $rc" | tee -a "$LOG"; rc=1; fi
else
  run
fi

complete=no
if [ "$rc" = 0 ] && python - "$NAME" "$SEED" <<'PY'
import json, sys
from prometheus import ledger
name, seed = sys.argv[1], sys.argv[2]
path = f"runs/{name}/torch/ledger{'_seed' + seed if seed else ''}.jsonl"
ledger.verify(path)
rows = [json.loads(l) for l in open(path)]
seeds = {int(seed)} if seed else {r["seed"] for r in rows if r["event"] == "cycle"}
assert seeds, "no cycles in the ledger"
for s in seeds:
    cyc = {(r["condition"], r["cycle"]) for r in rows if r["event"] == "cycle" and r["seed"] == s}
    cycles = rows[0]["config"]["main"]["cycles"]
    assert cyc == {(c, t) for c in rows[0]["config"]["main"]["conditions"] for t in range(1, cycles + 1)}, f"missing cycles for seed {s}"
    assert any(r["event"] == "eval_c0_final" and r["seed"] == s for r in rows), "no final C0 evaluation"
    assert sum(r["event"] == "anchors_final" and r["seed"] == s for r in rows) == len(rows[0]["config"]["main"]["conditions"]), "missing final anchors"
assert rows[-1]["event"] == "session_end" and rows[-1]["status"] == "complete", rows[-1].get("status")
print("ledger chain ok; every cycle, final C0 and anchors present for seeds", sorted(seeds))
PY
then
  complete=yes
  python -m prometheus.analysis "runs/$NAME/torch" "$LABEL" > /dev/null
fi

# archive whatever exists, complete or not, so nothing needed lives only on the pod
find "runs/$NAME" -type f ! -name "MANIFEST*.sha256" -exec sha256sum {} + > "runs/$NAME/MANIFEST_$TAG.sha256"
tar czf "${TAG}_results.tgz" "runs/$NAME" "$LOG"
rm -rf /tmp/archive_check && mkdir /tmp/archive_check && tar xzf "${TAG}_results.tgz" -C /tmp/archive_check
(cd /tmp/archive_check && sha256sum -c --quiet "runs/$NAME/MANIFEST_$TAG.sha256")
sha256sum "${TAG}_results.tgz"
if [ "$complete" = yes ]; then
  echo "ARCHIVE_OK: complete run; archive reopened and every checksum verified. Download ${TAG}_results.tgz, check the hash above, then terminate the pod."
else
  echo "ARCHIVE_PARTIAL: the run did not complete (last runner exit $rc; see $LOG). Archive verified anyway; download it, then terminate the pod."
  exit 1
fi
