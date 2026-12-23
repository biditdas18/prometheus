# Project PROMETHEUS

The flame of intelligence.

PROMETHEUS investigates whether an AI system can demonstrate sustained, independently verifiable improvements in learning efficiency across successive learning cycles under a fixed computational budget.

Phase I: a bounded self-improving learning loop on consumer hardware. A small open-weight model chooses what to practice, generates problems, keeps only verifier-confirmed traces, trains with LoRA, faces sealed held-out evaluation, accepts or rolls back each update, and records every cycle in an append-only growth ledger.

Learning efficiency: eta_t = capability gained / resources consumed.

Exponential growth is the hypothesis under test, never a target to fake. Negative results are publishable results.

## Status

Pilot finished (December 2026). Main run pre-registered on December 19, 2026, amended on December 22 before any main-run data (`docs/PRE_REGISTRATION.md`). The main-run conditions are built: C0 frozen base, C2 PROMETHEUS loop (curriculum from the previous cycle's failures, rollback gate on a dev set, quarantine of rejected traces), C4 plain iterated rejection-sampling fine-tuning. No main-run results yet.

## Running

One entry point. It picks MLX on a Mac and PyTorch on an NVIDIA machine, resumes from the last finished step, and exits by itself when the work, the time limit or the dollar cap is reached.

```bash
python -m prometheus.run --config configs/smoke.yaml    # quick check; its scores mean nothing
python -m prometheus.run --config configs/pilot.yaml    # model selection pilot
```

| Option | Meaning |
|---|---|
| `--usd-per-hour` | The rate you are really paying. It drives the dollar cap, so always set it on rented hardware. |
| `--max-hours` | Time limit for this session. |
| `--models` | Run only these models from the config. |

**Run the smoke config first on every new machine.** The PyTorch path was developed without an NVIDIA GPU, so the first smoke run is its first real test. If it fails, stop and report the error; do not start the pilot.

### Mac

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-mlx.txt
.venv/bin/python -m prometheus.run --config configs/smoke.yaml
```

### RunPod

Use a PyTorch 2.6 or newer template, one RTX 4090, and a volume of at least 40 GB mounted at `/workspace`.

```bash
cd /workspace && git clone https://github.com/biditdas18/prometheus.git && cd prometheus
export HF_HOME=/workspace/hf
pip install -r requirements-cuda.txt && python -m pytest -q
python -m prometheus.run --config configs/smoke.yaml --usd-per-hour RATE
```

If the smoke run ends with `complete`, start the pilot. The last command stops the pod whether the run finishes, fails or hits its cap:

```bash
nohup sh -c 'python -m prometheus.run --config configs/pilot.yaml --usd-per-hour RATE; runpodctl stop pod $RUNPOD_POD_ID' > pilot.log 2>&1 &
```

Stopping keeps `/workspace`, which still costs a small storage fee. The cap covers time spent in the runner, not setup or storage. Check in the RunPod console that the pod really stopped.

### Kaggle

Turn on Internet and a GPU, clone into `/kaggle/working`, install `requirements-cuda.txt`, then run the same two commands without `--usd-per-hour`. Add `--max-hours 8` so the run ends before the session limit. Use Save & Run All for background runs. To resume in a new session, copy the previous `runs/` folder back first. Only one GPU is used.

### Main run and its smoke

`configs/smoke8.yaml` is the 8-cycle pipeline smoke (seed 999, labelled smoke, $3.00 cap); `configs/main.yaml` is the pre-registered run, one seed per pod (`--seeds N`). On a pod, `sh scripts/pod_run.sh smoke8 RATE` (smoke, with one deliberate interruption and resume) or `sh scripts/pod_run.sh main RATE SEED` (one main seed) fetches the model once, runs offline, then writes a checksummed archive of the whole run folder, adapter weights included, and reopens it to check every file. It prints `ARCHIVE_OK` only for a complete run, otherwise `ARCHIVE_PARTIAL` and a non-zero exit. Download the archive and check its hash before terminating the pod.

```bash
python -m prometheus.analysis runs/smoke8/torch smoke    # eta_t, transfer gap, thresholds, family bootstrap, saturation fits
```

### What comes out

`runs/<config>/<backend>/ledger.jsonl` is append-only and hash-chained: each entry records scores, confidence intervals, time, tokens, dollars, adapter hash and commit. Commit the ledgers. Samples and adapters stay local because of their size; keep the whole `runs/` folder. Energy figures use assumed wattages, not measurements.

Model-written code runs in a sandbox with no network, file access or new processes. The runner attacks the sandbox at startup and refuses to continue unless every attack is blocked. Do not bypass this.

## Documents

- Design plan: `docs/DESIGN_PLAN.md`
- Founding document: `docs/FOUNDING_DOCUMENT.md`
- Literature verification brief: Section 8 of the design plan

Founder: Bidit Das. Phase I deadline: January 15, 2027.
