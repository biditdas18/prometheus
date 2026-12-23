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

---

## Amendment 1, December 22, 2026 (before any main-run data)
Bidit's decisions on five items the frozen text above left open. The text above is unchanged. No main-run data existed when this was written; the only runs since the freeze are the pipeline dry runs on the MacBook.

### 1. C2 acceptance gate and rollback
Why it was open: the design names a full loop with rollback, but not the gate's signal, its rule, or what happens to traces from a rejected cycle.
- Gate signal: a fixed practised-family dev set, the same problems every cycle, 600 problems in the main run (75 per skill and level), disjoint from study problems and from the sealed practised exam. The unseen set and the GSM8K and MBPP anchors never influence the gate.
- Rule: reject a cycle's adapter if the dev score drops by more than 2.0 percentage points against the last accepted cycle and the paired bootstrap 95% interval of the difference excludes zero. Both conditions must hold.
- Intent: a safety brake for a catastrophic cycle, not fine-grained acceptance. A gate that fires on noise would make C2 differ from C4 by luck rather than mechanism.
- Detectable drop at n = 600: about 2.5 to 3.5 points before the interval excludes zero, and reliable detection (80% power) around 4 to 5 points, with the interval condition binding. Measured check against the pilot's 600-problem practised-family evaluations (seed 0, consecutive cycles): 3% to 16% of answers changed between cycles, giving an interval half-width of 1.4 to 3.1 points and an 80%-power drop of 2.0 to 4.5 points. Early cycles sit at the upper end. Where fewer than about 7% of answers change, which the pilot saw by cycle 3, the 2.0-point condition becomes the binding one.
- Rollback is real: traces verified in a rejected cycle are quarantined and excluded from all later training pools, because each cycle retrains from base on the accumulated pool. Quarantined traces are kept on disk and in the ledger, marked rejected, counted in cost, and never deleted. The next cycle samples from the last accepted adapter.
- C4 has no gate and no quarantine. That asymmetry is the mechanism being tested. Seeds, cycles, study budget, exams, evaluation schedule and backend are identical across conditions.

### 2. Curriculum allocation (C2 only)
Why it was open: "weakness-driven curriculum" was not defined.
- Study problems per cycle are identical to C4: 800 in the main run, 400 algebra and 400 code. Only the split across levels within a skill changes.
- Within each skill, levels 1 to 4 get problems in proportion to the previous cycle's verified-failure rate per level (the share of that level's study attempts that failed verification), with a floor of 10% of that skill's problems per level. Implementation: proportional shares; any level under 10% is raised to 10% and the other levels are rescaled to fill the rest, repeated until stable; integer counts by largest remainder, ties to the lower level.
- Cycle 1 is uniform across levels. Allocation for cycle t uses only study signals from cycle t-1. Never unseen or anchor results.
- Allocation and the failure rates that produced it are logged in every cycle's ledger entry.

### 3. Pool cap subsample
Why it was open: "stratified subsample" did not name the strata.
- Cap: 1,500 examples per cycle in the main run, 300 in the smoke.
- Stratified by skill and level, proportional to the accumulated verified pool's skill and level composition (largest remainder), uniform random within each stratum, deterministic given seed, condition and cycle.
- No equal-shares-per-cycle rule: older traces compete on the same terms as newer ones. A replay effect, if wanted, is a separate condition in later work.
- Identical in C2 and C4, except that C2's pool excludes quarantined traces (decision 1).

### 4. Retention reference
Why it was open: the 95% threshold did not say retention of what, against what.
- Retention is the practised-family dev score at cycle t divided by the dev score at cycle 1, on the same items, fixed in advance. Not against the best earlier cycle, since a maximum over cycles is partly noise and biases the reference upward. If C2 rejects cycle 1, the reference is the model accepted as of cycle 1, the base.
- Reported at cycles 4 and 8 with paired bootstrap intervals. The 95% threshold is judged on this definition.
- Also reported, descriptively, with intervals and no threshold: drop from the previous accepted cycle, and drop from the peak accepted cycle.
- Caveat recorded at amendment time: C2's gate reads the dev set, so C2's dev retention is partly a product of selection. The same ratio on the sealed practised exam is reported alongside, descriptively.

### 5. Smoke seed count and kill criterion
Why it was open: the kill criterion refers to a 2-seed smoke for variance, while the smoke as instructed uses one seed.
- The smoke uses one seed, 999. It is excluded from all main-run estimates and labelled smoke in every ledger entry and output path. Its exams are drawn from a separate seed block, so it never sees a main-run exam item.
- Amended kill criterion: variance is judged from the pilot spread and the five main-run seed trajectories, not from a 2-seed smoke. The smoke tests the pipeline only. A null result remains a non-kill outcome.

### Implementation facts fixed with this amendment
- Three evaluation sets, all fixed for the run and scored every cycle in both conditions: sealed practised exam (600 main, 80 smoke; the headline C_t), dev (600 main, 200 smoke; C2's gate), unseen (8 families per skill, 10 per family and level, 640 main; 2 per family and level, 128 smoke). Greedy decoding.
- External anchors: 200 GSM8K and 200 MBPP test items (data/anchors, with source, licence and sampling seed), 20 each in the smoke, base and final models only.
- Unseen families. Algebra: travel, fence, wages, ratio (from the pilot's held-out families) and coins, work, percent, consecutive (new). Code: eight groups of three list operations, none used in study.
- Dollar guard per pod (run cap) and in aggregate (project cap of $35 including prior spend). It also stops cleanly after any cycle whose projected remaining cost would break either cap. Each main-run pod gets a run cap that keeps the sum of the five pods under the project cap.

### Amendment 1 note, December 23, 2026 (before any main-run data)
The first seed-0 launch stopped before cycle 1 because the disjointness check found one prompt in both the sealed practised exam and the dev set (`exam/algebra/1/24` and `dev/algebra/1/300017`, a level-1 number puzzle). Both sets draw from the study families on separate random streams, and small level-1 templates can repeat. The dev set now skips any prompt already in the exam, as Amendment 1 already required ("disjoint ... from the sealed practised exam"). Effect: the main-run dev set keeps 600 problems at 75 per skill and level; one item is replaced (`dev/algebra/1/300017` by `dev/algebra/1/300075`). The exam and unseen sets are unchanged, and the smoke's three sets are byte-identical to those its ledger recorded. No model had been evaluated on the main-run sets.

---

## Amendment 2, December 22, 2026: total budget cap raised from $35 to about $42

Recorded December 23, 2026, after the main run had completed (all five seeds, C2 and C4, 8 cycles). The decisions below were made on December 22 and 23 while the run was in progress; this text was drafted then and committed here before any analysis of the main run.

The pre-registration set a $35 total hard cap, costed from the pilot ledger and the 8-cycle smoke projection, with a $5 per-pod guard for the main run.

On December 22, 2026, main seed 0 was launched alone under that guard, with seeds 1 to 4 conditional on the first C2 cycle projecting under $5 per pod. C2 cycle 1 completed and was accepted in 26.2 minutes. The runner then projected $6.74 per pod for all 16 cycles, above the $5 guard, and stopped cleanly with state saved and the partial archive extracted and checksum-verified. Seeds 1 to 4 did not launch.

The measured cycle cost, not any result, is what exceeded the projection. At the point of the decision, the only main-run outcome seen was seed 0 C2 cycle 1 exam scores (algebra 0.873, code 0.71, against base 0.737 and 0.517). No other seed, condition, or cycle had run, and no C2 versus C4 comparison existed.

Decision, December 22, 2026, about 11:46pm CST: raise the total cap from $35 to about $42 and the per-pod guard from $5 to $7, and run all five seeds. The alternatives were cutting seeds or cycles, which would have weakened the pre-registered design, or stopping after one partial seed. Design integrity was chosen over the original cap, and the raise is recorded here rather than absorbed silently.

Accounting at the decision: prior billed spend about $6.14 (pilot, smoke, and the two stopped seed 0 launches). Projected main run about $33.70 at $6.74 per pod across five pods, for a projected total of about $40 to $41 including setup overhead, inside the raised cap. Seed 0 restarted fresh alongside seeds 1 to 4 rather than resuming from cycle 1, because there was no clean route to upload the partial archive back to a pod; same seed and design, cycle 1 repeated, about $0.65 extra, counted in the total.

What did not change: model, conditions C0/C2/C4, seeds 0 to 4, 8 cycles, problem sets, gate rule, curriculum, pool cap, measures, and thresholds. The dollar frontier in the paper reports actual billed cost including setup, failures, and the repeated cycle, not runner-logged time alone.

Addendum, December 23, 2026, recorded before analysis: seed 1 ran slower than the other pods and stopped after C2 cycle 1 with a projection of $7.07 against its $7.00 guard, state saved and archive verified on the pod. At about 1:35am CST its guard alone was raised to $7.50 and it resumed in place on the same pod, so no completed work was lost or repaid; worst-case total at that point was about $41.50. By then, C2 exam scores through cycle 3 or 4 had been seen for seeds 0, 2, 3, and 4; no C4 cycle had completed, no C2 versus C4 comparison existed, and no analysis had been run. The reason for the raise was measured pod speed, not any result.

Closing accounting, December 23, 2026: all five seeds finished C2 and C4, 8 cycles each, ARCHIVE_OK, full archives with weights extracted and sha256-verified, all pods terminated, zero charging. Runner-logged main spend was $30.46 (seed 0 $5.70, seed 1 $6.67, seed 2 $6.24, seed 3 $6.25, seed 4 $5.60), about $36.60 including the prior $6.14. Billed by pod age at $0.89 per hour, including idle and extraction time, the project total is estimated at about $42.1 to $42.3, slightly over the about-$42 cap; the exact billed total from the RunPod console replaces this estimate in the paper's dollar frontier. RunPod's low-balance notice at 7:24am CST showed $4.73 remaining, so no further loading was needed.
