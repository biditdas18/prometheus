# Main run results (December 22 to 23, 2026)

**Setup.**
- **Model and training:** Qwen2.5-1.5B-Instruct, trained with LoRA, on one RTX 4090 per seed.
- **Runs:** seeds 0 to 4, 8 cycles each, runner commit `69b5375`.
- **Conditions:**
  - C0: the frozen base model.
  - C2: adaptive curriculum, dev gate and quarantine.
  - C4: uniform curriculum and no gate.
- **Pre-registration:** `docs/PRE_REGISTRATION.md`, with Amendments 1 and 2. Amendment 2 was committed as `9ffa4f3`, before any analysis.

**Sources.**
- Ledgers: the five per-seed ledgers in `results/main-2026-12-22/ledgers_logs/`. All hash chains verify, and each ledger has 16 cycle entries.
- Item files: one file per seed, condition, cycle and set in `results/main-2026-12-22/item_files/`, extracted from the checksum-verified full archives.
- Agreement: the item files reproduce every exam, dev and unseen score in the ledgers.

**Outputs.**
- `results/main-2026-12-22/analysis_item_level.json`: the pre-registered item-level bootstrap.
- `results/main-2026-12-22/analysis_all_seeds.json`: the seed-level summaries and the dollar frontier.

```
python -m prometheus.analysis --items results/main-2026-12-22/item_files 38.02 results/main-2026-12-22/ledgers_logs/seed*/runs/main/torch/ledger_seed*.jsonl
python -m prometheus.analysis --ledgers 38.02 results/main-2026-12-22/ledgers_logs/seed*/runs/main/torch/ledger_seed*.jsonl
```

## Intervals

All tables give the mean over five seeds, followed by a 95% interval.

- **Seed only:** resamples the 5 seeds with replacement and keeps the items fixed. This is the seed-to-seed variation. With five seeds a percentile bootstrap is somewhat narrow, so read it as a lower bound.
- **Seed and item (pre-registered, hierarchical):** each draw resamples the seeds, plus one common set of items that is applied to every resampled seed. Items are shared by all seeds, so seeds and items are crossed rather than nested. Items are paired on id and family.
- **Seed, family and item (pre-registered for transfer):** the same, except that the unseen draw first resamples families within each skill and then items within each family.
- **Replicates:** each interval uses 2,000 replicates with a fixed seed.

Unless a table says otherwise, the interval shown is seed and item. Transfer tables also show the family-level interval.

## Spend (exact, from the RunPod billing API)

| | billed | runner-logged |
|---|---|---|
| pilot | $2.75 | $2.35 |
| smoke | $2.00 | $1.01 |
| main-run pods | $38.02 | $30.46 for the five completed seeds |
| **project total** | **$42.77** | |

- **Over the cap:** the total is $0.77 above the cap of about $42 set in Amendment 2.
- **What the $38.02 contains:** the two seed-0 launches that stopped before the final run (the duplicate-prompt stop and the projection stop after C2 cycle 1), because $42.77 - $2.75 - $2.00 = $38.02.
- **The gap on the main pods:** billed minus runner-logged is $7.56. That money is pod time the runner's clock does not see: setup, package install, model download, tests, the two stopped launches, archive extraction and idle time before termination. The records do not split the $7.56 between those causes.
- **Per-cycle dollars:** each cycle's runner cost multiplied by 38.02 / 30.46 = 1.248. This spreads every main-pod cost, including the stopped launches and extraction, over the completed cycles, as Amendment 2 requires for the dollar frontier.

## 1. Learning efficiency (eta_t, primary)

eta_t = (C_t - C_{t-1}) / R_t, where C_t is the sealed practised exam score (600 items) and R_t is the billed all-in cost of the cycle. eta_t is in exam fraction per billed dollar.

| cycle | C2 eta | C4 eta | C2 exam | C4 exam |
|---|---|---|---|---|
| 0 | | | 0.627 | 0.627 |
| 1 | 0.327 (0.253, 0.400) | 0.311 (0.244, 0.380) | 0.774 (0.742, 0.804) | 0.766 (0.735, 0.796) |
| 2 | 0.135 (0.094, 0.184) | 0.139 (0.092, 0.190) | 0.836 | 0.825 |
| 3 | 0.068 (0.026, 0.108) | 0.064 (0.025, 0.105) | 0.868 (0.840, 0.892) | 0.853 (0.824, 0.880) |
| 4 | 0.043 (0.006, 0.082) | 0.056 (0.011, 0.104) | 0.887 | 0.876 |
| 5 | 0.048 (0.013, 0.084) | 0.015 (-0.028, 0.061) | 0.909 | 0.882 |
| 6 | 0.008 (-0.021, 0.038) | 0.026 (-0.003, 0.057) | 0.913 | 0.893 |
| 7 | 0.007 (-0.019, 0.035) | 0.040 (-0.012, 0.088) | 0.916 | 0.909 |
| 8 | 0.025 (-0.007, 0.058) | 0.007 (-0.027, 0.048) | 0.928 (0.906, 0.948) | 0.912 (0.889, 0.934) |

- **eta_t falls by more than an order of magnitude in both conditions.** Cycle 1 delivers half of the 8-cycle gain, and cycles 1 to 3 deliver 80%.
  - In C2, every interval from cycle 6 on includes zero.
  - In C4, every interval from cycle 5 on includes zero.
- **Cumulative efficiency after 8 cycles:** 0.082 (0.071, 0.095) for C2 and 0.085 (0.073, 0.097) for C4.
- **Marginal cost of an exam point:**
  - Cycle 1: $0.031 per point (C2) and $0.032 (C4).
  - Cycles 6 to 8 together: $0.75 per point (C2) and $0.42 (C4), which is 24 and 13 times dearer.
  - Cycle cost stayed flat throughout, at $0.46 (C2) and $0.42 (C4) per cycle.
- **There is no sign of growth in efficiency.** The data show diminishing returns. The same shape holds per GPU-hour, per million tokens and per training dollar alone (see `analysis_all_seeds.json`).
- **The slowdown is not only a ceiling effect.** Levels 1 and 2 reached 95 to 100% by cycle 2. At cycle 8, level-4 items still stood at 0.85 (C2) and 0.79 to 0.82 (C4).

**Saturation forms.** Each form was fitted on cycles 1 to 5 of the seed-mean exam curve and tested on cycles 6 to 8.

| form | C2 test RMSE | C4 test RMSE |
|---|---|---|
| exponential approach | 0.37 pt | 1.48 pt |
| logistic | 0.40 pt (t0 at the grid edge) | 1.68 pt |
| power law | 1.28 pt | 0.51 pt |

- The best form differs between conditions, and also from seed to seed.
- Every test error is below the seed SD of the exam (1.0 to 2.5 points).
- So the data do not identify the functional form or the asymptote. They support only concave growth with eta_t falling towards zero.

## 2. C2 versus C4

| measure | C2 minus C4 |
|---|---|
| exam, cycle 8 | +1.6 pt (-1.1, +4.2) |
| exam, cycles 1 to 8 | +0.7 to +2.7 pt; only cycle 5 excludes zero, at +2.7 (+0.5, +5.0), uncorrected across 8 cycles |
| unseen, cycle 8 | -0.5 pt (-2.4, +1.2); family-level (-3.2, +1.8) |
| cumulative efficiency ratio - 1, mean of per-seed ratios | -2.1% (-11.8%, +8.5%) |
| ratio of mean efficiencies - 1 | -2.6% (-12.0%, +8.3%) |
| cumulative billed cost per run | +$0.28 (+0.18, +0.38) seed t-interval; C2 about 8% dearer |

- **Pre-registered threshold, at least 20% efficiency gain over the strongest baseline: not met.** The interval excludes +20%.
- **Exploratory, not pre-registered: level-4 items.** C2 spent about twice C4's study budget on level 4. At cycle 8 it was ahead there by +5.3 points in algebra and +4.0 in code, but the five-seed intervals include zero.
- **Attribution.** The gate never rejected (section 5) and quarantine therefore never held anything. In this run the C2 minus C4 contrast is in practice adaptive against uniform level allocation.
  - Both conditions evaluated dev every cycle, so the gate added no cost difference.
  - There is no C3 and no gate-only arm. The design therefore cannot attribute an effect to the gate or to the curriculum when a regression occurs, and this run had none.

## 3. Transfer to unseen families (co-primary)

Unseen gain at cycle 8 over base (0.603; 640 items, 8 families per skill):

| | C2 | C4 |
|---|---|---|
| pooled: seed + item | +2.4 pt (-0.1, +5.1) | +2.9 pt (+0.5, +5.5) |
| pooled: seed + family + item (pre-registered) | (-2.4, +7.3) | (-1.4, +7.4) |
| algebra families, family-level | -1.2 (-8.4, +5.5) | -0.3 (-6.1, +5.9) |
| code families, family-level | +6.1 (-0.5, +12.7) | +6.2 (-0.4, +12.3) |
| leave-one-family-out range, pooled | +1.3 to +3.6 | +2.0 to +3.8 |
| transfer gap (exam gain - unseen gain), family-level | 27.7 pt (21.3, 33.9) | 25.6 pt (19.7, 31.4) |

- **Pre-registered threshold, positive unseen gain with a 95% interval excluding zero: not met** in either condition under the pre-registered family-level interval. This was the expected outcome.
- **Code families:** item-level intervals exclude zero (C2 +2.2 to +10.2; C4 +2.2 to +10.0). Family-level intervals just include zero.
  - The two largest per-family gains were pipeline_valuemap (+16 to +20 points) and pipeline_position (+12 to +15).
- **Algebra families:** coins fell 10 to 15 points and ratio 9 to 15, in both conditions, while travel rose 14. Algebra transfer nets to about zero.
- **The unseen curve is flat after cycle 1:** C2 scored 0.631 at cycle 1 and 0.628 at cycle 8.

## 4. Retention

The dev score of the model accepted at cycle t, divided by the dev score of the model accepted at cycle 1. The dev set is 600 fixed practised-family items.

| | C2 | C4 |
|---|---|---|
| cycle 4 | 1.131 (1.095, 1.171) | 1.120 (1.085, 1.157) |
| cycle 8 | 1.171 (1.131, 1.216) | 1.153 (1.119, 1.192) |
| change from peak accepted at cycle 8 | +0.2 pt (-1.5, +1.5) | +0.1 pt (-1.4, +1.3) |

- **Pre-registered threshold, retention of at least 95%: met** in both conditions.
- This is the least informative of the three thresholds. Retention is measured on the families being practised, so scores rise and the test passes easily.

## 5. The gate

- **Decisions:** 40 C2 gate decisions, 0 rollbacks.
- **Largest drop:** -1.3 dev points against the last accepted model. No candidate dropped more than 2 points, and no interval lay wholly below zero. The median interval half-width was 2.0 points; the pre-registered detection limit is about 2.5 to 3.5 points.
- **What this means for the gate claim:** the gate was armed, logged and evaluated every cycle, but it was never tested.
  - Nothing here shows that it prevents regressions, improves efficiency, or is free in a run where it fires.
  - What the run does show concerns the recipe, not the gate: retraining from base each cycle, with a stratified capped pool of verified traces, produced no consecutive-model regression the gate could see in 40 transitions. C4 shows the same, with no seed-mean drop between consecutive cycles.

## 6. External anchors (GSM8K and MBPP, 200 items each, base against cycle 8)

Base scores: GSM8K 0.730, MBPP 0.495.

| change | C2 | C4 |
|---|---|---|
| pooled | +1.0 pt (-2.0, +3.9) | -0.5 pt (-3.5, +2.6) |
| GSM8K | -0.1 pt (-4.3, +4.3) | -0.8 pt (-5.4, +3.6) |
| MBPP | +2.0 pt (-2.1, +6.3) | -0.2 pt (-4.3, +4.0) |

- No detectable change on either benchmark.
- With 200 items each, changes of about 4 to 5 points cannot be excluded.

## 7. Dollar frontier (billed)

Cumulative billed dollars per run, including half of the base evaluation and headroom; the exam score is in brackets.

| cycle | C2 | C4 |
|---|---|---|
| 0 | $0.15 (0.627) | $0.15 (0.627) |
| 1 | $0.61 (0.774) | $0.60 (0.766) |
| 2 | $1.07 (0.836) | $1.03 (0.825) |
| 3 | $1.54 (0.868) | $1.46 (0.853) |
| 4 | $1.99 (0.887) | $1.87 (0.876) |
| 5 | $2.45 (0.909) | $2.28 (0.882) |
| 6 | $2.90 (0.913) | $2.71 (0.893) |
| 7 | $3.36 (0.916) | $3.12 (0.909) |
| 8 | $3.83 (0.928) | $3.54 (0.912) |

- **Late cycles:** cycles 6 to 8 took about 36% of each run's dollars, and delivered 6% of C2's exam gain and 10% of C4's.
- **Evaluation:** about a third of each cycle's cost.
- **Whole project:** $42.77 billed bought the pilot, the smoke, the two stopped launches and ten 8-cycle runs.

## Did any conclusion change with item-level intervals and billed dollars?

Every headline conclusion and every threshold verdict is unchanged. Three statements get weaker:

1. **Code-family transfer.** It was "positive, family interval excludes zero" in the ledger-only analysis. It is now "positive at item level; family-level interval just includes zero", because resampling items within families widens the interval.
2. **Late-cycle efficiency.** C2's cycle-8 eta and C4's cycles 5 to 8 now have intervals that include zero, so efficiency is indistinguishable from zero over a longer stretch than before.
3. **C4 pooled unseen gain.** It now excludes zero at item level (+0.5 to +5.5), but not at family level, which is the pre-registered test. The threshold verdict stays "not met".

Two numbers moved because of the billed figures:

- Dollar figures rose by about 5%, from the estimated $36.06 for the main run to the billed $38.02.
- The marginal cost of a point in cycles 6 to 8 rose to $0.75 (C2) and $0.42 (C4).

## What the data support

1. Verifier-filtered iterated self-training on generated problems gives large in-distribution gains on a 1.5B model: +30.1 points for C2 (26.3, 34.1) and +28.5 for C4 (24.8, 32.4), at about $3.50 to $3.80 billed per 8-cycle run.
2. Learning efficiency declines steeply and monotonically. Growth in efficiency is rejected, and the marginal cost per point rises 13 to 24 times by cycles 6 to 8.
3. Transfer is small. Unseen families gain about 2.5 points, and the pre-registered family-level interval includes zero. Code families gain about 6 points; algebra families net to zero, with two of them declining. GSM8K and MBPP show no detectable change.
4. The adaptive curriculum with gate does not beat uniform iterated rejection sampling on efficiency: -2% (-12% to +9%).
5. Retention on the practised families passes trivially.
6. Under this recipe consecutive models did not regress. The largest drop in 40 C2 transitions was 1.3 points.

## What the data do not support

1. Any claim of exponential or accelerating improvement.
2. That the gate or the quarantine works. Neither ever acted.
3. Separating gate and curriculum effects. There is no C3 and no gate-only arm.
4. A specific saturation law or asymptote.
5. Generalisation beyond one 1.5B model, LoRA, two synthetic skills and their generator-specific verifiers.

## Defect found during analysis

The ledger's `unseen_vs_base` gain fields paired items by id alone, but unseen ids repeat across the 8 families. The effect was large: seed 0's ledger shows +5.8 points where the true gain is +2.2.

- **Unaffected:** the scores themselves, the exam, dev and anchor gains, the gate and retention. All of these use unique ids.
- **This analysis:** pairs on (id, family) using the item files.
- **Code fix:** `loop.item_key` now pairs on (id, family) for future runs, with a test.
