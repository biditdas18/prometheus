# PROMETHEUS Main Run Results Package

All five seeds (0-4), C2 and C4, 8 cycles each, completed Dec 23, 2026. Every cycle accepted, gate never rejected. ARCHIVE_OK each pod.

## Contents
- ledgers_logs/seedN/ : extracted ledgers, per-cycle state and usage, analysis, manifest (raw exam/dev/unseen/attempts jsonl stay in full archives), runner and pod logs for every seed and cycle. Adapter weights are NOT duplicated here; they are in the full archives below.
- config_main_as_committed.yaml : repo config at commit 69b5375
- config_main_as_run.txt : cap values actually used on pods
- PROMETHEUS_Cap_Amendment_Draft.md : Amendment 2 draft, commit to pre-registration BEFORE analysis
- PROMETHEUS_Experiment_Design_Reference.html : design diagram and decision log
- MANIFEST.json : archive inventory with sha256

## Full archives with weights (1.1 GB each, sha256-verified)
Stored at ~/workspace/projects/prometheus/runs/main-2026-12-22/ on Muse side:
- seed 0: main_seed0_full_results.tgz (1103408507 bytes) 45792978c6b5ed9d6b15064e4cbf6f94567068eb6102bbf3dbd951dc63859ae9  main_seed0_full_results.tgz
- seed 1: main_seed1_results.tgz (1103393141 bytes) 0e6fbf0c292814761a8f90474340510b7dec7aaf2266056b36327757a0ebd83f  main_seed1_results.tgz
- seed 2: main_seed2_results.tgz (1103463530 bytes) e5d28af1efb8af4d79cac613b1a4ef4a3082f17f46139aa5ea6a25d87a87c988  main_seed2_results.tgz
- seed 3: main_seed3_results.tgz (1102950985 bytes) c3dc9443c1ba678d8d33a506e5bb8af211a3362fca23e4789bd4416dcb4a2d38  main_seed3_results.tgz
- seed 4: main_seed4_results.tgz (1103121441 bytes) b8c43875e4e88aa7ea087a884d9715cd9003e9ee7fec94b24125d90c92dd969f  main_seed4_results.tgz

Note: main_seed0_results.tgz in that folder is the earlier cycle-1 partial archive, kept separate. Seed 0 full archive is main_seed0_full_results.tgz.

## Spend
Runner-logged main $30.46, about $36.60 with prior. Billed estimate about $42.1-42.3 total, exact from RunPod console.

## For Claude
1. Commit Amendment 2 to docs/PRE_REGISTRATION.md first, original untouched.
2. Then analysis from ledgers_logs: eta_t curve, C2 vs C4, transfer, dollar frontier, anchors.
3. Weights available in full archives if re-evaluation needed; ask Bidit/Muse for transfer.
