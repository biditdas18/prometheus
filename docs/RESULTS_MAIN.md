# Main run results (December 22 to 23, 2026)

Qwen2.5-1.5B-Instruct, LoRA, one RTX 4090 per seed, seeds 0 to 4, conditions C0 (frozen), C2 (adaptive curriculum, dev gate, quarantine) and C4 (uniform curriculum, no gate), 8 cycles each, runner commit `69b5375`. Pre-registration: `docs/PRE_REGISTRATION.md` with Amendments 1 and 2 (Amendment 2 committed as `9ffa4f3` before this analysis).

Source: the five per-seed ledgers in `results/main-2026-12-22/ledgers_logs/`, all hash chains verified, 16 cycle entries each. Numbers: `results/main-2026-12-22/analysis_all_seeds.json`, produced by

    python -m prometheus.analysis --ledgers 36.06 results/main-2026-12-22/ledgers_logs/seed*/runs/main/torch/ledger_seed*.jsonl

## How the intervals are built, and what they leave out

- **Seed interval:** t-interval over the five seeds (4 degrees of freedom). This is the seed-to-seed variation Bidit asked for. All conditions see the same exam items, so seed intervals do not include item-sampling noise.
- **Combined interval:** seed interval widened by one item standard error, added in quadrature and not divided by the number of seeds. This is conservative. For the exam and dev it uses each seed's paired item bootstrap from the ledger; for unseen it uses an unpaired binomial error (see the defect below).
- **Not done yet:** the pre-registered hierarchical bootstrap that resamples seeds and then items needs the per-item files (`exam/dev/unseen` jsonl per cycle). They are in the full archives, not in `ledgers_logs/`. Getting them needs a file transfer only, no GPU. Until then, read "combined" as an upper bound on the hierarchical interval's width.
- **Dollars:** the per-cycle runner cost, scaled by billed over runner-logged main-run spend. The billed figure is an estimate: $36.06, which is the midpoint of the $42.1 to $42.3 project estimate minus $6.14 prior spend. The scale factor is 1.184. Every dollar figure in this file changes with the exact RunPod console total. Ratios between C2 and C4 do not.

## Defect found during analysis

The ledger's `unseen_vs_base` gain fields are wrong. They paired items by id alone, but unseen ids repeat across the 8 families (`unseen/algebra/1/0` exists once per family), so each item was compared with another family's base result. Seed 0 is an example: the ledger recorded an unseen gain of +5.8 points, while the true score difference is +2.2 points.

- **Not affected:** the scores themselves, the exam, dev and anchor gains, the gate and retention. Those sets have unique ids.
- **This analysis** computes unseen gains from score differences, which are exact.
- **Code fix:** `loop.item_key` now pairs on (id, family) for future runs, with a test.
- **Pods:** the per-seed `analysis_main.json` produced on the pods used the per-item files and is consistent with the corrected numbers.

## 1. Learning efficiency (eta_t, primary)

eta_t = (C_t - C_{t-1}) / R_t on the sealed practised exam (600 items), where R_t is the all-in cost of cycle t. Values are exam points (fraction) per billed dollar, as the mean over seeds with the seed 95% interval.

| cycle | C2 eta (per $) | C4 eta (per $) | C2 exam C_t | C4 exam C_t |
|---|---|---|---|---|
| 0 (base) | | | 0.627 | 0.627 |
| 1 | 0.344 (0.284, 0.404) | 0.328 (0.293, 0.363) | 0.774 (0.761, 0.788) | 0.766 (0.756, 0.776) |
| 2 | 0.142 (0.108, 0.176) | 0.146 (0.095, 0.198) | 0.836 (0.814, 0.859) | 0.825 (0.808, 0.843) |
| 3 | 0.071 (0.028, 0.114) | 0.068 (0.041, 0.094) | 0.868 (0.850, 0.886) | 0.853 (0.830, 0.875) |
| 4 | 0.045 (0.010, 0.081) | 0.059 (0.007, 0.112) | 0.887 (0.864, 0.910) | 0.876 (0.849, 0.904) |
| 5 | 0.050 (0.012, 0.089) | 0.016 (-0.040, 0.072) | 0.909 (0.896, 0.922) | 0.882 (0.863, 0.902) |
| 6 | 0.008 (-0.011, 0.028) | 0.028 (0.015, 0.040) | 0.913 (0.895, 0.931) | 0.893 (0.871, 0.915) |
| 7 | 0.007 (-0.006, 0.021) | 0.042 (-0.024, 0.107) | 0.916 (0.897, 0.935) | 0.909 (0.879, 0.940) |
| 8 | 0.026 (-0.005, 0.057) | 0.008 (-0.032, 0.048) | 0.928 (0.905, 0.950) | 0.912 (0.890, 0.934) |

- **eta_t falls by more than an order of magnitude in both conditions.** Cycle 1 delivers about half the 8-cycle gain, and cycles 1 to 3 about 80%. From cycle 6 on, every C2 seed interval for eta includes zero.
- **The cost of a point grows steeply.** Cycle 1 cost about $0.03 per exam point in both conditions. Cycles 6 to 8 together cost about $0.71 per point in C2 and $0.40 in C4, so the marginal cost rose 13 to 25 times while cycle cost stayed flat at about $0.40 to $0.44.
- **There is no sign of growth in efficiency.** Exponential growth in eta_t is rejected for this setup. What the data show is diminishing returns.
- **Other units show the same shape.** The same curve appears per GPU-hour, per million tokens, and per training dollar alone (all in the JSON file).
- **This is not only a ceiling.** The exam ends at 93%. Level 1 and 2 items are at 95 to 100%, but level 4 items are at 0.85 (C2) and 0.79 to 0.82 (C4), so headroom remained on the hardest items while gains slowed.

**Saturation forms** were fitted on cycles 1 to 5 and tested on cycles 6 to 8, using the seed-mean exam curve.

| form | C2 test RMSE | C4 test RMSE |
|---|---|---|
| exponential approach | 0.37 points | 1.48 points |
| logistic | 0.40 points (t0 at the grid edge) | 1.68 points |
| power law | 1.28 points | 0.51 points |

- The best form differs by condition, and per seed it differs too (C2: 2 exponential, 2 power law, 1 logistic; C4: 4 power law, 1 logistic).
- The test errors are below the seed SD of the exam score (1.0 to 2.5 points). The data therefore do not identify the functional form or the asymptote: three test points against this noise cannot separate them.
- What is supported is the qualitative claim: concave growth with eta_t falling towards zero by cycles 6 to 8.

## 2. C2 versus C4 (does the full loop beat plain iterated rejection sampling?)

| measure (cycle 8) | C2 minus C4, mean (seed 95%) | per seed |
|---|---|---|
| exam score | +1.6 points (-2.0, +5.1) | -2.0, -0.8, +2.8, +4.7, +3.2 |
| unseen score | -0.5 points (-2.0, +1.0) | |
| cumulative billed cost per seed | +$0.27 (+0.18, +0.36), C2 about 8% dearer | |
| cumulative efficiency ratio minus 1 | -2.1% (-15.8%, +11.6%) | -14.6, -12.4, +2.7, +11.4, +2.5 |

- **Pre-registered threshold, at least a 20% efficiency gain over the strongest baseline: not met.** The point estimate is -2%, and the interval excludes +20%.
- C2 led C4 on the exam at every cycle by 0.7 to 2.7 points, but no cycle's seed interval excludes zero.
- Exploratory, not pre-registered: C2 put about twice the problems on level 4. At cycle 8 it was ahead on level-4 algebra by +5.3 points (-0.03, +10.7) and on level-4 code by +4.0 (-5.9, +13.9). The advantage sits where the curriculum spent its budget, but it is not significant at five seeds.

**Attribution.** C2 differs from C4 in curriculum, gate and quarantine. The gate never rejected (section 5) and the quarantine therefore never held anything. In this run the gate was evaluated every cycle but changed no decision. Both conditions paid for dev evaluation every cycle, so it did not change cost either.

The C2 minus C4 comparison is therefore, in practice, adaptive against uniform level allocation. What the run cannot say is how the gate or quarantine would perform when a regression does happen. There is no C3 (budget-matched fixed curriculum) and no gate-only arm, so neither mechanism's value under stress can be estimated here.

## 3. Transfer to unseen families (co-primary)

Unseen score gain at cycle 8 over base (0.603), computed as score differences (see the defect above):

| | C2 | C4 |
|---|---|---|
| pooled, seed 95% | +2.4 points (+1.3, +3.6) | +2.9 points (+2.0, +3.9) |
| pooled, family and seed bootstrap 95% (pre-registered: family-level) | (-2.4, +6.8) | (-1.1, +7.1) |
| algebra families | -1.2 (family bootstrap -8.1, +5.1) | -0.3 (-5.7, +5.1) |
| code families | +6.1 (family bootstrap +0.7, +11.5) | +6.2 (+0.9, +11.1) |
| leave-one-family-out range, pooled | +1.3 to +3.6 | +2.0 to +3.8 |
| transfer gap (exam gain minus unseen gain) | 27.7 points (25.1, 30.2) | 25.6 points (22.8, 28.4) |

- **Pre-registered threshold, positive unseen gains with a 95% interval excluding zero: not met** under the pre-registered family-level interval. The pre-registration expected this to fail.
- **The five seeds agree that the pooled unseen score rose about 2 to 3 points,** but that is mostly the three or four unseen code families. Across families it is not distinguishable from zero.
- **Unseen code families improved.** The family bootstrap interval excludes zero in both conditions; pipeline_valuemap rose about +18 points and pipeline_position about +13.
- **Two unseen algebra families declined in both conditions:** coins (-15 points in C2, -10.5 in C4) and ratio (-15, -9). travel improved (+14). Algebra transfer nets to about zero.
- **The unseen curve is flat after cycle 1** (0.630 at cycle 1, 0.628 at cycle 8 for C2). Whatever transfers is learnt in the first cycle.
- **The transfer gap is large and grows with cycles.** Nearly all of the 25 to 30 point exam gain is specific to the practised families.

## 4. Retention

Dev score (600 practised-family items, fixed across cycles) of the model accepted at cycle t, divided by that of the model accepted at cycle 1:

| | C2 | C4 |
|---|---|---|
| cycle 4 | 1.131 (1.089, 1.172) | 1.120 (1.084, 1.156) |
| cycle 8 | 1.171 (1.133, 1.209) | 1.153 (1.128, 1.179) |
| exam ratio at cycle 8 (descriptive) | 1.198 | 1.190 |
| largest drop from previous accepted, seed mean | none below +0.3 points | none below +0.07 points |
| change from peak accepted at cycle 8 | +0.2 points (-1.6, +1.9) | +0.1 points (-1.4, +1.5) |

- **Pre-registered threshold, retention of at least 95%: met** in both conditions, with every seed above 1.07.
- This is the weakest of the three thresholds. Retention is measured on the same families the model keeps practising, so rising scores make it easy to pass. It says nothing about forgetting outside the practised distribution. For that, see the anchors and the unseen algebra declines.

## 5. The gate

- **40 C2 gate decisions, 0 rollbacks.** The largest dev drop against the last accepted model was -1.3 points; no candidate dropped by more than the 2.0-point threshold, and no interval lay wholly below zero. The median interval half-width was 2.0 points.
- **What this means for the gate claim:** the gate was never tested. These cycles never produced a regression large enough for a 600-item dev set to see, and the pre-registered detection limit is about 2.5 to 3.5 points.
- **We cannot claim** that the gate protects against regressions, that it improves efficiency, or that it costs nothing in a run where it fires.
- **We can claim:**
  - the gate rule was armed, logged and evaluated every cycle;
  - under this recipe (retrain from base each cycle, stratified pool cap, verifier-filtered traces), consecutive models never regressed by more than 1.3 dev points in 40 transitions;
  - C4 shows the same: its largest seed-mean drop between consecutive cycles was zero.
- In short, the regressions the gate guards against did not occur in this setup. That is a finding about the recipe, not evidence for the gate.

## 6. External anchors (GSM8K and MBPP, 200 items each, base against cycle 8)

Base scores: GSM8K 0.730 and MBPP 0.495.

| change (points) | C2, seed 95% | C2, combined | C4, seed 95% | C4, combined |
|---|---|---|---|---|
| pooled | +1.0 (-1.0, +2.9) | (-2.9, +4.8) | -0.5 (-1.8, +0.8) | (-4.2, +3.2) |
| GSM8K | -0.1 (-2.0, +1.8) | (-5.4, +5.2) | -0.8 (-2.5, +0.9) | (-6.1, +4.5) |
| MBPP | +2.0 (-0.7, +4.7) | (-3.2, +7.2) | -0.2 (-1.6, +1.2) | (-5.1, +4.7) |

- **There is no detectable change on either public benchmark.** About 30 points of in-distribution gain left GSM8K and MBPP within about ±2 points.
- With 200 items per anchor, the item noise alone is about ±5 points, so a drop of up to about 5 points cannot be excluded.

## 7. Dollar frontier

Cumulative billed dollars per seed per condition, including half of the base evaluation and headroom. Exam C_t is in parentheses.

| cycle | C2 | C4 |
|---|---|---|
| 0 | $0.14 (0.627) | $0.14 (0.627) |
| 1 | $0.57 (0.774) | $0.57 (0.766) |
| 2 | $1.01 (0.836) | $0.98 (0.825) |
| 3 | $1.46 (0.868) | $1.38 (0.853) |
| 4 | $1.89 (0.887) | $1.77 (0.876) |
| 5 | $2.32 (0.909) | $2.17 (0.882) |
| 6 | $2.75 (0.913) | $2.57 (0.893) |
| 7 | $3.19 (0.916) | $2.96 (0.909) |
| 8 | $3.63 (0.928) | $3.36 (0.912) |

At the project level:

- **Total spend:** the project's whole spend is about $42.2 billed. That covers the pilot, the smoke, two stopped seed-0 launches, the repeated seed-0 cycle 1, five full seeds and final evaluations.
- **What the main run bought:** about 30 exam points per seed per condition (10 condition-seed runs), a gain of about +2.5 unseen points that is mostly code, and no anchor change. That cost about $36 billed, including final C0 and anchor evaluations.
- **Cost of the last three cycles:** cycles 6 to 8 took about 36% of each run's dollars and delivered 6% of C2's exam gain and 10% of C4's.
- **Evaluation share:** evaluation is about a third of each cycle's cost, because three 600-item sets are scored every cycle.

## What the data support

1. Iterated verifier-filtered self-training on generated problems gives large in-distribution gains on a 1.5B model: about +29 to +30 exam points in 8 cycles, consistent across five seeds (seed SD 1.8 points), for about $3.50 per run.
2. Learning efficiency eta_t declines steeply and monotonically. The data reject growing efficiency and show diminishing returns, with the marginal cost per point rising more than tenfold by cycles 6 to 8.
3. Gains barely transfer. Unseen families rose about +2.5 points pooled, carried by code families; algebra families net to zero, with two families declining. Public benchmarks did not move detectably.
4. The adaptive curriculum with gate did not beat plain uniform iterated rejection sampling on efficiency (-2%, interval -16% to +12%). The pre-registered 20% threshold fails.
5. Retention on practised families passes trivially, because scores rise.
6. Under this recipe, consecutive models did not regress: at most 1.3 dev points in 40 C2 transitions.

## What the data do not support

1. **Any claim of exponential or accelerating improvement.** None.
2. **That the gate works.** It never fired; it is untested.
3. **That quarantine works.** It never held a trace.
4. **Separating curriculum from gate effects under regressions.** No C3, no gate-only arm. In this run the comparison reduces to adaptive against uniform levels.
5. **A specific saturation law or asymptote.** The forms are indistinguishable at this noise level.
6. **Generalisation to other models, sizes, task generators, verifiers or real benchmarks.** One model, two synthetic skills.
7. **Claims at the item level of precision.** That waits for the hierarchical bootstrap.
8. **Absolute dollar figures beyond about ±1%.** They wait for the RunPod console total.

## Still open

- Per-item exam, dev and unseen files from the full archives, so the pre-registered hierarchical bootstrap and paired unseen intervals can replace the conservative intervals here. This is a file transfer, not re-evaluation.
- The exact billed total from the RunPod console. Rerun with that figure as the first argument.
- No GPU re-evaluation is needed for anything above.
