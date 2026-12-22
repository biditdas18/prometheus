#!/bin/sh
# 8-cycle pipeline smoke on one RunPod Secure Cloud RTX 4090. Usage: sh scripts/smoke8_pod.sh RATE
# RATE is the pod's real hourly price in dollars. The run stops itself at $3.00 or if the projected
# total would exceed it. The pod is NOT stopped here: download the archive first, then terminate it.
set -eu
RATE=${1:?usage: sh scripts/smoke8_pod.sh USD_PER_HOUR}
export HF_HOME=${HF_HOME:-/workspace/hf}
pip install -q -r requirements-cuda.txt
python -m pytest -q
# deliberate interruption after a completed cycle, then resume from the checkpoint
python -m prometheus.run --config configs/smoke8.yaml --usd-per-hour "$RATE" --interrupt-after C2:3 2>&1 | tee -a runs/smoke8.log
python -m prometheus.run --config configs/smoke8.yaml --usd-per-hour "$RATE" 2>&1 | tee -a runs/smoke8.log
python -m prometheus.analysis runs/smoke8/torch smoke > /dev/null
python -c "from prometheus import ledger; print('ledger chain ok', ledger.verify('runs/smoke8/torch/ledger.jsonl')[:12])"
# archive with checksums, then reopen it elsewhere and check every file
find runs/smoke8 -type f ! -name MANIFEST.sha256 -exec sha256sum {} + > runs/smoke8/MANIFEST.sha256
tar czf smoke8_results.tgz runs/smoke8 runs/smoke8.log
rm -rf /tmp/smoke8_check && mkdir /tmp/smoke8_check && tar xzf smoke8_results.tgz -C /tmp/smoke8_check
(cd /tmp/smoke8_check && sha256sum -c --quiet runs/smoke8/MANIFEST.sha256)
sha256sum smoke8_results.tgz
echo "ARCHIVE_OK: download smoke8_results.tgz, check the sha256 above on the Mac, then terminate the pod"
