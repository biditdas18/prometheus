# PROMETHEUS main-run pre-registration
Frozen Dec 19, 2026, before any main-run data. Pilot-informed choices disclosed below.

## Question and claim
How does learning efficiency saturate, and what does each point of capability cost, when a small model trains on its own verified solutions under a hard dollar cap? Primary claim is about loop behaviour, not absolute capability.

## Pilot summary and disclosed pilot-informed choices
Pilot (seed 0, Dec 16-19, 2026): practised-family gains large and flattening by cycle 3; unseen-family transfer near zero in all runs (Mac 3B unseen +1.3/+0.5/+0.3 across cycles; GPU 3B -7 regression did not replicate and is treated as run variance). GPU adapters/samples lost on pod termination; ledgers survive. Choices made because of the pilot, disclosed: 1.5B only, practised-type eta_t primary with transfer co-primary, fixed per-cycle training pool cap, wider unseen set.

## Design
- Model: Qwen2.5-1.5B-Instruct. LoRA rank 16, LR 1e-4, 2 epochs, loss on completion tokens only, retrain from base each cycle.
- Conditions: C0 frozen base (eval only), C2 full loop, C4 plain iterated rejection-sampling fine-tuning. Same seeds, cycles, study budget, sealed exams across conditions. Symmetric, one backend.
- Seeds: 0,1,2,3,4 for C2 and C4, paired across conditions.
- Cycles: 8.
- Study per cycle: 800 fresh problems (400 algebra, 400 code), 4 attempts each, temperature 0.7, deterministic verification, max 2 traces per problem.
- Fixed training budget: pool capped at 1,500 examples per cycle, stratified subsample of accumulated verified traces.
- Evaluation per cycle: sealed practised-type set and wider unseen set, greedy decoding, paired vs base and previous cycle. Dev evaluation at cycles 0, 4, 8.
- Wider unseen set: at least 8 unseen families per skill, difficulty-matched, per-family reporting, family-level bootstrap, leave-one-family-out transfer estimate.
- External anchor: one public benchmark subset per skill (algebra: GSM8K subset; code: MBPP subset), evaluated pre/post only, never trained on. Secondary check; headline stays on the generator.
- Difficulty calibration: base-model headroom pass@1/pass@k per skill and level reported.

## Budget and execution
- Hard external cap: $35 total project GPU spend (about $2.35 already logged in pilot; main run must fit in the remainder). Runner dollar guard enforced; Auto-Pay off.
- Secure Cloud RTX 4090 only ($0.89/hour verified Dec 16). No Community pods.
- 5 seeds in parallel on 5 pods, one overnight run. Extract and checksum adapters, samples, ledgers and verify archive opens before terminating any pod. Verify zero pods charging after.
- Failed/stalled pod spend reported separately, never inside R_t.

## Estimands
1. Primary: eta_t = (C_t - C_{t-1}) / R_t on sealed practised types, R_t all-in (generation + training + evaluation), in dollars, GPU-hours, tokens. Train-only and cumulative efficiency alongside.
2. Co-primary: transfer gap on wider unseen set, named in abstract either way.
3. Original thresholds retained, reported met or failed: at least 20% efficiency gain over strongest baseline; retention at least 95%; positive unseen gains with 95% CI excluding zero (expected to fail; retained anyway).

## Analysis
- Seed is a unit of analysis; per-seed trajectories; hierarchical bootstrap by seed and item; family-level intervals for transfer.
- Saturation forms: exponential, logistic, power-law. Fit cycles 1-5, test out-of-sample cycles 6-8.
- Results split by skill, level, family, not only pooled.
- Pilot data excluded from main-run estimates.
- Attribution per cycle: generator duplicate/novelty rate, verifier coverage, pass@k and diversity, plasticity probe.
- Threats-to-validity section in manuscript: synthetic distribution, single model family, template simplicity, exact verification vs real grading, each paired with mitigation.

## Kill criteria
Stop only if costed plan cannot reach 8 cycles and 5 seeds for C2/C4 inside the cap, or 2-seed smoke shows variance making eta_t unidentifiable at feasible seed count. Null result is not a kill criterion.

## Venue and timeline
TIME 2027 (WWW workshop): submit Jan 4, 2027 11:59pm AoE, anonymised, no repo link, no arXiv before Feb 1 notification, OpenReview profile complete before Jan 4, AI-use disclosure. Build/smoke Dec 20-22, main run one overnight Dec 23-Jan 1 window, analysis/manuscript Jan 2-3.
