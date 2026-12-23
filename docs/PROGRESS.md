# Progress log

Newest first. Numbers come from the ledgers under `runs/`; if this file and a ledger disagree, the ledger is right.

## 2026-12-23 (TIME 2027 manuscript in the ACM template)

Manuscript ported to `docs/paper/time2027/main.tex` with `acmart` options `sigconf,anonymous,review`, as the TIME 2027 call recommends (long papers: 8 pages of content plus references and appendix, at most 12; double-blind; AI-use disclosure required; due January 4, 2027 AoE). Built PDF: 7 pages including references. Five figures drawn by `scripts/figures.py` from the saved analysis files only; captions state what each shows and does not. Exam-by-level curves added to the analysis output for Figure 2 (no other output changed). Every reference checked against its arXiv record; nine titles or author lists corrected from the earlier draft. The Markdown draft is replaced by the LaTeX source. Cost labels: billed all-in $42.77, runner-logged main $30.46, overage not attributable to extraction alone.

## 2026-12-23 (item-level analysis, billed spend, manuscript draft)

Exact billed spend from the RunPod billing API: $42.77 (pilot $2.75, smoke $2.00, main-run pods $38.02 including the two stopped seed-0 launches, setup, extraction and idle time), $0.77 over the about-$42 cap. Runner-logged cost of the ten completed main runs: $30.46. Per-cycle dollars now scale runner cost by 38.02 / 30.46.

Pre-registered item-level bootstrap run from the per-item files (crossed over seeds and items, paired on id and family; family level for transfer); the item files reproduce every ledger score. No threshold verdict changed. Weaker than the ledger-only analysis: code-family transfer (family-level interval now includes zero) and late-cycle efficiency (intervals include zero from cycle 6 in C2 and cycle 5 in C4). Results in `docs/RESULTS_MAIN.md`; anonymised manuscript draft in `docs/paper/time2027_draft.md` (figures not yet rendered). Item files committed in `3a07187`.

## 2026-12-23 (main-run analysis)

Ledger-only analysis of all five seeds in `docs/RESULTS_MAIN.md` (numbers in `results/main-2026-12-22/analysis_all_seeds.json`); manuscript outline in `docs/TIME_OUTLINE.md`. Exam +30.1 (C2) and +28.5 (C4) points over 8 cycles; eta_t falls from about 0.34 to near zero per billed dollar by cycles 6 to 8; C2 against C4 efficiency -2% (seed 95% -16% to +12%), threshold failed; unseen +2.4 and +2.9 points pooled, family-level interval includes zero, threshold failed; retention 1.17 and 1.15, met; anchors unchanged within about 2 points; gate 0 rollbacks in 40 decisions. Defect found: the ledger's unseen gains paired items by an id that repeats across families; analysis uses score differences, and `loop.item_key` fixes pairing for future runs. Pending: per-item files for the hierarchical bootstrap, and the RunPod console total.

## 2026-12-23 (main run)

**Main run complete: five seeds (0 to 4), C2 and C4, 8 cycles each, from commit `69b5375`.** All five ledger chains verify; each has 16 cycle entries. Every one of the 40 C2 cycles was accepted: the gate never rejected. Every pod ended ARCHIVE_OK; full archives with adapter weights (about 1.1 GB each) are held off-repo with SHA-256 values in `results/main-2026-12-22/MANIFEST.json`. Ledgers, logs, per-cycle state and usage are in `results/main-2026-12-22/ledgers_logs/`.

**Cap raised (Amendment 2).** Seed 0, launched alone under the $5 guard, projected $6.74 per pod after C2 cycle 1 and stopped cleanly. The project cap went from $35 to about $42 and the per-pod guard to $7; seed 0 restarted fresh alongside seeds 1 to 4. Seed 1 stopped after its C2 cycle 1 at a $7.07 projection; its guard alone went to $7.50 and it resumed in place. `configs/main.yaml` now holds the as-run caps.

**Spend.** Runner-logged main run $30.46 (seed 0 $5.70, seed 1 $6.67, seed 2 $6.24, seed 3 $6.25, seed 4 $5.60); prior billed spend $6.14; runner-logged total about $36.60. Billed estimate by pod age about $42.1 to $42.3, slightly over the about-$42 cap; the exact RunPod console figure is still to be recorded and replaces this estimate in the dollar frontier.

## 2026-12-23

**Smoke (8 cycles, seed 999, one RTX 4090, run by Bidit on December 22): pipeline worked; extraction did not.** Ledger committed at `runs/smoke8/torch/ledger.jsonl`; chain verifies. Runner-logged spend $1.01 of the $3.00 ceiling at $0.89 per hour; RunPod's billed total, which includes setup, the failed resume and archiving, is higher and not yet recorded. Bidit confirmed no pod is charging.

| Proof point | Result |
|---|---|
| 8 cycles, C2 and C4 | Pass: 16 cycle entries, final C0 and anchors present |
| Disjointness | Pass: asserted at start and every cycle; exams 80 / unseen 128 / dev 200 |
| Gate | Ran every C2 cycle; no rollback. Closest: cycle 7, dev -3.5 points (-7.5 to +0.5), interval touched zero, accepted. Quarantine was not exercised on the GPU; it is covered by the fake-model test only |
| Pool cap | Bound from cycle 3 in both conditions |
| Resume | Pass: interrupted after C2 cycle 3; rebuilt state equal to saved state for cycles 1 to 3 |
| C0 at cycle 8 | Answers identical to cycle 0 on all three sets |
| Guard | Armed: $3.00 run cap, $35 project cap, projection logged after every cycle |
| Extraction | **Fail**: adapter weights were not extracted before termination; ledgers, logs, samples and analysis kept |

**Failures during the smoke.** The first launch failed in `apply_chat_template` (jinja2 3.1.4 in the image). The first resume failed twice with Hugging Face 429 errors: transformers 5.27 turns on Hub kernels by default whenever the `kernels` package is installed, and looked up `kernels-community/rotary` when training started. The old pod script piped the runner through `tee`, which hid the failure, and printed ARCHIVE_OK. About 33 minutes passed between the failed resume and the successful one; that time is outside R_t.

**Measured per cycle** (wall-clock; dollars at $0.89 per hour): C2 233 s mean (220 to 241), C4 229 s (221 to 242), about $0.057 per cycle. Evaluation took about 108 s, generation 60 s, training 19 s at 125 examples rising to 45 to 50 s once the cap bound at 300, model loading about 20 s. Cycle time was flat after cycle 2.

**Fixes** (before any main-run launch): jinja2 pinned to 3.1.6 or newer; Hub kernels off (`USE_HUB_KERNELS=NO` and `use_kernels=False`) and every step after the model download offline; `scripts/pod_run.sh` replaces the smoke script, uses no pipes, distinguishes complete, failed, capped and interrupted runs by exit code, checks the ledger for every cycle, archives the whole run folder with adapter weights, and prints ARCHIVE_OK only for a complete run whose archive was reopened and checksum-verified. Single-seed runs now write `ledger_seedN.jsonl`, so the five pods' archives unpack into one tree. Main-run cap set to $5.00 per pod.

**Caveat:** the smoke ran with Hub kernels on; the main run will not, so its timings and numerics differ slightly from the smoke.

**Seed 0, first main launch: stopped before cycle 1 by the disjointness check** (one level-1 prompt in both exam and dev at main-run sizes; smoke sizes had no collision). Runner spend $0.14, logged as failed-launch spend outside R_t; pod terminated, partial archive verified. Fix: dev skips exam prompts; one dev item changes (Amendment 1 note of December 23). A test now builds the exams at the configured main and smoke sizes and runs the check; it fails on the old code.

## 2026-12-22

**Main-run build finished; smoke not yet run; no GPU spend.** Bidit's instruction of December 22 asked for the 8-cycle smoke. It was not launched because the main-run conditions did not exist yet. Bidit then decided the five open design items (recorded as Amendment 1 in `docs/PRE_REGISTRATION.md`), and the build followed them.

**Built**
- C2 and C4 as separate conditions (`prometheus/loop.py`). C2: curriculum from the previous cycle's study failure rate per level with a 10% floor per level; gate on a fixed dev set (reject only if dev drops more than 2.0 points and the paired 95% interval excludes zero); traces from a rejected cycle quarantined from all later training. C4: uniform levels, no gate, no quarantine. Shared: fresh study problems, at most two verified traces per problem, accumulated pool, proportional stratified cap by skill and level, retraining from base, identical evaluations every cycle. C0 is the base model at cycles 0 and 8.
- Three fixed evaluation sets: sealed practised exam (headline), dev (gate), and unseen with 8 families per skill. New algebra families: coins, work, percent, consecutive, joining the pilot's travel, fence, wages and ratio. Code: eight groups of three list operations, none used in study.
- External anchors: 200 GSM8K and 200 MBPP test items committed under `data/anchors` with source, licence and sampling seed. MBPP is scored by running the dataset's own asserts in the existing sandbox.
- Disjointness asserted in code every cycle (families, prompts, random streams). Dollar guard per run and against the $35 project cap including prior spend, plus a projection check after every cycle that stops cleanly if the remaining work would break either cap. Each finished cycle saves its state; on resume the rebuilt state must equal it or the run stops.
- Analysis (`prometheus/analysis.py`): eta_t in dollars, GPU-hours and tokens, cumulative efficiency, transfer gap, threshold checks, per-family results, family-level bootstrap, leave-one-family-out, hierarchical bootstrap over seeds then items, and exponential, power-law and logistic fits on cycles 1 to 5 scored on 6 to 8.

**Verified, at zero GPU spend**
- Fake-model tests (`tests/test_loop.py`, all 12 tests pass): a collapsing cycle is rolled back in C2 and not in C4; its traces never reach a later training set; the cap binds and holds; an interrupted run resumed to states identical to the uninterrupted run; no duplicate ledger entries; the saturation fit recovers a known curve.
- Real 1.5B dry runs on the MacBook (MLX, 3 cycles, tiny sizes): uninterrupted run, and the same run interrupted after C2 cycle 2 and resumed. All six saved cycle states match exactly, including adapter hashes. The cap bound from cycle 2 or 3. C0 re-evaluated at the end gave answers identical to cycle 0. All ledger chains verify. A run at an inflated price stopped at the hard cap; a second one stopped on the projection check.
- Pilot answer-flip rates were used to check the gate's detectable drop (see Amendment 1).

## 2026-12-18

**Both MacBook runs completed on December 16**, at 6:42 and 9:03 AM Central. Gain over the base model in percentage points, 95% interval from resampling problems, seed 0:

| Run | Same problem families as study | Unseen families |
|---|---|---|
| 1.5B, cycle 3 | +23.2 (19.5 to 26.8) | +2.8 (0.2 to 5.5) |
| 3B, cycle 1 | +10.8 (7.7 to 14.0) | +1.3 (-1.3 to 3.8) |

- **1.5B:** same-family gains levelled off at cycle 3 on both machines (+1.5 on the MacBook and +1.0 on the GPU over cycle 2, both intervals including zero).
- **3B: the GPU regression on unseen families did not replicate.** Same model, settings and seed number gave -7.0 (-10.0 to -4.0) on the GPU and +1.3 (-1.3 to 3.8) here. Random streams differ between the machines, so these are separate draws of training data. Run-to-run variation is therefore larger than the intervals above, which only resample problems. The cause is not established, because the GPU samples are lost.
- **Consequence:** the recommendation of December 16 to drop the 3B because it regresses rested on one run and is withdrawn.
- **Kill check:** unchanged. After one round no run has an interval above zero on unseen families; every run does on the study families. Waiting for Bidit's decision. The main experiment is not built and nothing is pre-registered, so the December 19 pre-registration date is at risk.
- **Spend:** no new external spend.

### 3B cycles 2 and 3 on the MacBook (started December 18, evening)

**Decision (Bidit, December 18):** finish the 3B's three cycles on the MacBook before settling the main-run design and budget, to learn whether the GPU regression on unseen families was run-to-run variance or a real model difference. No external GPU spend.

**Gate, fixed before the run:** if unseen-family gain stays at or above zero through cycle 3, treat the GPU regression as variance and go on to an all-GPU main-run design. If it turns clearly negative, revisit whether the 3B belongs in the main run as a contrast condition. Pre-registration follows the result; target is the evening of December 19.

**Config change:** `configs/diag_3b.yaml` goes from `cycles: 1` to `cycles: 3`, and `max_hours` from 8 to 14 because the remaining work is estimated at about 7.8 hours. Verifiers, evaluation splits, study size, sampling counts and learning rate are unchanged.

**Resume check, done before starting:** runner code is identical to the commit that produced cycle 1. The cycle 1 adapter matches its ledger hash, its 1,414 kept traces and 800 study problems regenerate exactly from the saved files, and its scores recompute to the ledger values. Cycle 1 is reused, not rerun. A backup was taken first.

## 2026-12-16

**Failure and fix**
- The first smoke run on a rented RTX 4090 ran out of GPU memory at the first training step. Sampling and the base evaluation had finished. The pilot did not run. Cost: $0.05, as reported from that ledger.
- Cause: the trainer kept every layer's activations and built full-vocabulary scores for whole batches. Fixed with gradient checkpointing and a loss that scores only completion tokens, 512 at a time. Batch size, learning rate, verifiers, evaluation splits and acceptance rules are unchanged.
- Checked on the MacBook's GPU with the PyTorch path: the same batch fell from 17.1 GB to 5.9 GB, with loss and gradient norm matching to within 0.003. A worst-case batch (4 sequences of about 1,570 tokens) took 8.0 GB for the 1.5B and 12.9 GB for the 3B. Not yet confirmed on an NVIDIA card.
- Every GPU run now trains on one worst-case batch per model before anything else, so a memory problem shows up in the first minutes.

**MacBook pilot, Qwen2.5-1.5B-Instruct, seed 0: incomplete.** It stopped during cycle 1 sampling after about one hour when its session ended, and has been restarted from the last finished step. Finished so far:

| Skill and level | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Algebra, pass@1 / pass@8 | 0.91 / 1.00 | 0.85 / 1.00 | 0.60 / 1.00 | 0.55 / 0.94 |
| Code, pass@1 / pass@8 | 0.70 / 0.98 | 0.60 / 0.84 | 0.38 / 0.62 | 0.20 / 0.54 |

These are 100 development problems per cell with 8 samples each. They show room to improve, not improvement. Base scores on unseen template families, greedy, 300 problems per skill: algebra 0.71, code 0.33.

### GPU pilot results (RTX 4090, seed 0, commit `ac808aa`)

The memory fix worked: peak training memory was 8.9 GB for the 3B. Smoke and pilot both completed. Gain over the base model in percentage points, pooled over both skills, 600 problems per column, 95% interval from resampling problems:

| Model | Cycle | Same problem families as study | Unseen families |
|---|---|---|---|
| 1.5B, GPU | 1 | +12.2 (9.0 to 15.5) | +0.5 (-2.0 to 3.0) |
| 1.5B, GPU | 2 | +21.0 (17.3 to 24.8) | -1.7 (-4.2 to 0.8) |
| 1.5B, GPU | 3 | +22.0 (18.3 to 25.8) | +1.7 (-1.2 to 4.5) |
| 1.5B, MacBook | 1 | +11.0 (7.8 to 14.2) | +1.7 (-1.2 to 4.3) |
| 1.5B, MacBook | 2 | +21.7 (18.2 to 25.3) | +3.0 (0.2 to 5.8) |
| 3B, GPU | 1 | +9.5 (7.0 to 12.0) | **-7.0 (-10.0 to -4.0)** |
| 3B, GPU | 2 | +13.3 (10.3 to 16.5) | **-7.3 (-10.5 to -4.2)** |
| 3B, GPU | 3 | +16.0 (12.8 to 19.2) | **-7.2 (-10.3 to -4.0)** |

**Kill check.** The approved rule asks for a positive pooled one-round gain with an interval above zero for at least one model. It did not say which problems. On the families used for study, both models pass. On unseen families, neither passes and the 3B regresses. Building the main experiment is paused until Bidit decides.

**Weakness in the unseen-family test.** Unseen algebra has only two families. On the MacBook the 1.5B base already scores 0.85 to 1.00 on one of them (`fence`), so the other (`travel`) drives nearly all of the change. The intervals resample problems, not families, so they understate uncertainty about transfer in general. The 3B's loss is concentrated in level 2 algebra (-35 points after cycle 1), which suggests one template, but its samples were lost and this is not confirmed. Unseen code also shows no gain: the 3B is at -6.3 (-10.3 to -2.7) after cycle 3.

**Lost data.** The pod was terminated and its volume deleted. All GPU adapters are gone. Only the two ledgers and the log were recovered, so GPU scores cannot be rescored. Both ledger chains verify; a note about the loss was appended to each.

**Next:** rerun 3B cycle 1 on the MacBook to see what its transfer failures look like.

**Spend to date, as logged by the runner:** $2.35 external GPU ($0.05 failed smoke, $0.10 smoke, $2.20 pilot, at $0.89 per hour). Pod setup, restarts and storage are not included.

## 2026-12-15

**Done**
- Plan approved, including: the PROMETHEUS loop also runs on the external GPU, one reference price for all compute, three seeds before a second model, a pooled kill test, verified traces kept after a rollback, and the 20% threshold judged on cumulative efficiency at equal spend.
- Built the pilot runner: algebra and code generators, deterministic verifiers, sandbox, MLX and PyTorch LoRA backends, hash-chained ledger, dollar and time caps, resume.
- Started the Qwen2.5-1.5B-Instruct pilot on the MacBook, seed 0.

**Decisions and reasons**
- Algebra scoring ignores output format. In the first smoke test many "wrong" answers were right but lacked `\boxed{}`, so strict scoring would have counted learning the format as a gain. Format compliance is recorded separately.
- Held-out code families got easier operations mixed in. On 16 problems the 1.5B base scored 1 of 16 on them, too close to the floor to show a change.
- Pilot training uses only the model's own verified traces, with no gold anchors or replay, so a gain can be credited to self-improvement.
- MLX AdamW now applies bias correction, as PyTorch does. Without it the MacBook's adapter norm was about four times the PyTorch one on identical data.
- Final-test template families exist in code but have not been sampled for any model.

**Results:** none yet. Smoke-run scores are too small to mean anything.

**Spend:** $0 external GPU.

**Not checked:** the PyTorch path on an NVIDIA GPU; the sandbox on x86 Linux; float16 training on Kaggle T4 cards. Energy figures use assumed wattages.
