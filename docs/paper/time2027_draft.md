<!--
Draft for anonymous submission to TIME 2027. Before submission:
- check the venue template and page limit;
- render the figures;
- reread the related-work citations against their final versions.
No author names, affiliations, acknowledgements or repository links belong in this file.
Every number comes from docs/RESULTS_MAIN.md and results/main-2026-12-22/analysis_*.json.
-->

# Diminishing Returns at Four Dollars a Run: A Pre-registered Measurement of Learning Efficiency in Iterated Self-Training of a Small Language Model

Anonymous authors

## Abstract

Claims that language models can improve themselves seldom report what each unit of improvement costs, or how that cost changes over iterations. We measure it.

**Setup.**
- A 1.5B-parameter instruction-tuned model trains on its own verifier-confirmed solutions to procedurally generated algebra and code problems.
- It runs for eight cycles under a hard dollar cap, on five seeds.
- Two conditions are compared: an adaptive loop (failure-weighted curriculum, a regression gate on a fixed development set, and quarantine of rejected data) and plain iterated rejection-sampling fine-tuning.
- The design, measures and thresholds were pre-registered. Two dated amendments, one of which raised the budget cap, are reported in full.

**Results.**
- **In-distribution gains are large:** +30.1 points on a sealed practised-family exam (95% CI 26.3 to 34.1) for the adaptive loop and +28.5 (24.8 to 32.4) for the plain loop.
- **Learning efficiency decays steeply.** Exam points per billed dollar fall more than tenfold from cycle 1 to cycles 6 to 8, and the marginal cost of a point rises 13 to 24 times.
- **Transfer is small.** Unseen problem families gain about 2.5 points; the pre-registered family-level interval includes zero. GSM8K and MBPP do not change detectably.
- **The adaptive loop does not beat the plain loop** on efficiency (-2%, CI -12% to +9%).
- **Its regression gate never fired** in 40 decisions, so the gate itself was not tested.

The whole study cost $42.77 in billed cloud GPU time. We release the protocol, the hash-chained ledgers and the item-level results as a template for reporting the cost of self-improvement.

## 1 Introduction

A growing line of work trains language models on data they produce themselves, keeping only outputs that pass a verifier [STaR; ReST-EM; Absolute Zero; SEAL]. These papers report that a model improves. They rarely report how much each improvement cost, or whether later improvements cost more than earlier ones.

For anyone deciding whether to run such a loop for longer, that trajectory is the quantity that matters. If capability per unit of compute held steady or rose with iteration, more cycles would be cheap. If it decays, the loop has a natural stopping point, and the claim of self-improvement needs a price attached.

We define learning efficiency at cycle t as

  eta_t = (C_t - C_{t-1}) / R_t,

where C_t is accuracy on a sealed held-out exam and R_t is the all-in cost of the cycle in billed dollars: generation, training and evaluation, with GPU-hours and tokens reported alongside. We pre-registered the hypothesis that eta_t grows, and treated it as a hypothesis to reject, not a target. Prior theory and experiments predicted decay [Liu et al. 2026; Song et al. 2025; ReST-EM].

**Contributions.**
1. A budget-capped measurement protocol with sealed evaluation sets, deterministic verifiers and an append-only, hash-chained ledger of every cycle's data, decisions and cost. Every deviation from the pre-registration is reported.
2. eta_t curves for five seeds and two conditions, with intervals that resample both seeds and items.
3. A co-primary transfer measurement on 16 held-out problem families and two public benchmarks.
4. A null comparison: an adaptive curriculum with a regression gate against plain iterated rejection sampling, matched in study budget.

We claim no novelty for the loop itself. Every component has been published (Section 2). The contribution is the measurement.

## 2 Related work

**Verifier-filtered self-training.**
- STaR keeps only rationales that reach the correct answer and retrains from the base model each round [Zelikman et al. 2022]. ReST and ReST-EM scale the same idea with reward-model or binary filters [Gulcehre et al. 2023; Singh et al. 2024].
- Self-Instruct, Self-Rewarding language models and SPIN generate or judge their own training data [Wang et al. 2023; Yuan et al. 2024; Chen et al. 2024].
- Absolute Zero, R-Zero and SOAR let a model propose its own tasks [Zhao et al. 2025; R-Zero 2026; Sundaram et al. 2026]. SEC selects skills and difficulties with a bandit [Chen et al. 2025].
- Across these papers most of the gain arrives in the first few iterations [Singh et al. 2024; Chen et al. 2024]. Song et al. show that the generation-verification gap closes within a few rounds and can be non-positive for small models. Liu et al. prove that iterated verifier-filtered fine-tuning is bounded.
- Our results are consistent with this literature. We add a cost-normalised, multi-seed trajectory under a fixed budget.

**Systems for recursive self-improvement.** STOP, ADAS, Gödel Agent and the Darwin Gödel Machine improve scaffolds or agent code with frozen weights [Zelikman et al. 2024; Hu et al. 2025; Yin et al. 2025; Zhang et al. 2026]. Surina et al. find that harnesses evolved this way do not reliably get better at improving.

**Gates, ledgers and measurement hazards.**
- Keep-or-rollback gates have been published:
  - on a sealed judge [Huang et al. 2026];
  - on a deterministic verifier with a permutation test and a JSONL log, for prompt optimisation on a single local machine [Wang and Kong 2026];
  - on regression checks for fine-tuned small models [Pioneer Agent 2026].
- Hu and Tang quantify the winner's curse when acceptance decisions are made on small selection sets.
- We use a gate of this kind. Our evidence on it is negative in the narrow sense that the gate was never triggered.

**Synthetic data and forgetting.**
- Recursive training on a model's own outputs can collapse the distribution [Shumailov et al. 2024]. Accumulating data [Gerstgrasser et al. 2024] and verifying it [Feng et al. 2025] mitigate this.
- LoRA forgets less but also learns less than full fine-tuning [Biderman et al. 2024]. Under a compute budget, simple baselines match specialised continual-learning methods [Prabhu et al. 2023].

## 3 Setup

**Model and training.**
- Qwen2.5-1.5B-Instruct, with LoRA rank 16 (scale 2.0), learning rate 1e-4, 2 epochs and batch size 4.
- The loss is applied to completion tokens only.
- Each cycle's adapter is trained from the base model on the current pool, following ReST-EM; adapters are not stacked.

**Tasks and verifiers.** There are two procedurally generated skills, each with four difficulty levels:
- **Algebra word problems,** verified by exact numeric match.
- **Short Python list transformations,** verified by sandboxed unit tests.

Practised families are disjoint from unseen families. The unseen set has 8 families per skill:
- algebra: four families held out in the pilot and four new ones;
- code: eight compositions of three list operations, none of them used in study.

**One cycle.**
1. Draw 800 fresh study problems. In C2 the allocation across levels follows the previous cycle's failure rate, with a 10% floor per level; in C4 it is uniform.
2. Sample 4 attempts per problem from the current accepted adapter at temperature 0.7, and keep at most 2 verified traces per problem.
3. Add the traces to an accumulated pool. Draw a training set of at most 1,500 traces, stratified by skill and level in proportion to the pool.
4. Train, then evaluate with greedy decoding on three fixed sets:
   - the sealed practised exam (600 items; C_t);
   - a development set (600 items, disjoint from the exam), which C2 uses as its gate;
   - the unseen-family set (640 items).

**Conditions.**
- **C0:** the frozen base model.
- **C2:** curriculum, gate and quarantine. The gate rejects a cycle's adapter if the development score falls by more than 2.0 points against the last accepted adapter *and* the paired bootstrap 95% interval of the change lies wholly below zero. Traces from a rejected cycle are quarantined and never trained on.
- **C4:** uniform levels, no gate and no quarantine. This is plain iterated rejection-sampling fine-tuning.

Seeds, cycles, study budget, evaluation sets, evaluation schedule and backend are identical across C2 and C4. Both conditions score the development set every cycle, so their costs differ only through what they generate and train on.

**External anchors.** 200 GSM8K and 200 MBPP test items, evaluated on the base model and on each condition's cycle-8 model. They are never trained on.

**Cost.**
- Each cycle's wall-clock time on one RTX 4090 cloud pod is logged per phase.
- Dollar figures are billed, not estimated. The runner-logged cost is scaled by the ratio of billed to runner-logged spend on the main-run pods (1.248). This spreads setup, model download, stopped launches, archive extraction and idle time over the completed cycles.

**Safeguards.**
- The learner cannot read or modify the evaluation sets, verifiers, budget or ledger.
- Each pod has a dollar guard, and the project has a cap. Both stop a run cleanly when a projection after any cycle would breach them.
- Every ledger entry carries the hash of the previous entry.

## 4 Pre-registration and deviations

The design, measures, five seeds, conditions and three thresholds were pre-registered before any main-run data existed:
1. at least a 20% efficiency gain over the strongest baseline;
2. retention of at least 95%;
3. a positive unseen-family gain with a 95% interval excluding zero.

**Amendment 1** fixed the gate rule, the curriculum floor, the stratified pool cap, the retention reference (the development score of the model accepted at cycle 1) and the smoke-test plan.

**Amendment 2: the budget cap was raised.**
- The original cap was $35. After one C2 cycle of the first seed, the runner projected $6.74 per pod against a $5 guard and stopped cleanly.
- The cap was raised to about $42 and the per-pod guard to $7. One slow seed's guard was later raised to $7.50.
- Both decisions are dated. The amendment records which outcomes had been seen when each was made: one seed's first-cycle exam score, and later C2 scores through cycle 3 or 4. No C2 against C4 comparison existed at either point.
- The amendment was written during the run and committed after it finished, before any analysis.
- Final spend was $42.77 billed, $0.77 over the raised cap. The overage is pod time outside the runner's clock, which the billing records do not break down further.

**Other deviations.**
- The first launch stopped on a disjointness assertion: one level-1 problem appeared in both the exam and the development set. One development item was replaced before relaunch, and this was recorded as a note to Amendment 1.
- An analysis-time defect: the ledger's unseen-gain fields paired items by an identifier that repeats across families. All unseen results here pair items on identifier and family using the item-level files. No decision in the run depended on those fields.

## 5 Results

All intervals are 95% percentile intervals from 2,000 replicates of a crossed bootstrap. Each replicate resamples the five seeds and one common set of evaluation items, which every seed shares. For transfer, the replicate resamples families within each skill and then items within each family. Seed-only intervals are in the supplementary material.

### 5.1 Efficiency decays

![Figure 1](fig1_eta.pdf)
*Figure 1: eta_t (exam points per billed dollar) by cycle, C2 and C4, mean over seeds with 95% intervals; inset shows cumulative efficiency.*

**Table 1. Learning efficiency and exam accuracy by cycle** (mean over 5 seeds, 95% CI).

| cycle | eta, C2 (per $) | eta, C4 (per $) | exam, C2 | exam, C4 |
|---|---|---|---|---|
| 0 | | | 0.627 | 0.627 |
| 1 | 0.327 (0.253, 0.400) | 0.311 (0.244, 0.380) | 0.774 | 0.766 |
| 2 | 0.135 (0.094, 0.184) | 0.139 (0.092, 0.190) | 0.836 | 0.825 |
| 3 | 0.068 (0.026, 0.108) | 0.064 (0.025, 0.105) | 0.868 | 0.853 |
| 4 | 0.043 (0.006, 0.082) | 0.056 (0.011, 0.104) | 0.887 | 0.876 |
| 5 | 0.048 (0.013, 0.084) | 0.015 (-0.028, 0.061) | 0.909 | 0.882 |
| 6 | 0.008 (-0.021, 0.038) | 0.026 (-0.003, 0.057) | 0.913 | 0.893 |
| 7 | 0.007 (-0.019, 0.035) | 0.040 (-0.012, 0.088) | 0.916 | 0.909 |
| 8 | 0.025 (-0.007, 0.058) | 0.007 (-0.027, 0.048) | 0.928 | 0.912 |

**Both conditions improve the exam by about 30 points:** +30.1 (26.3, 34.1) for C2 and +28.5 (24.8, 32.4) for C4. The seed SD of the final score is 1.8 points.

**The gain is front-loaded.** Half arrives in cycle 1 and 80% by cycle 3. From cycle 6 (C2) or cycle 5 (C4) onwards, no cycle's efficiency interval excludes zero.

**Cost per cycle is flat while the gain per cycle shrinks.** Each cycle costs $0.46 in C2 and $0.42 in C4. The marginal cost of an exam point rises:
- cycle 1: about $0.03 in both conditions;
- cycles 6 to 8: $0.75 in C2 and $0.42 in C4.

The same shape appears per GPU-hour, per million tokens and per training dollar alone.

**The decay is not only a ceiling effect.** Level-1 and level-2 items reach 95 to 100% by cycle 2. At cycle 8, level-4 items stand at 0.85 (C2) and 0.79 to 0.82 (C4). The model keeps headroom on the hardest items while its rate of gain falls.

**The functional form is not identified.** We fitted exponential-approach, logistic and power-law curves on cycles 1 to 5 and tested them on cycles 6 to 8.
- The best form differs by condition: exponential for C2 with test RMSE 0.37 points; power law for C4 with 0.51.
- It also differs by seed.
- All test errors are below the seed SD of the exam score.
- We therefore claim concave growth with efficiency falling towards zero, and no particular law or asymptote.

![Figure 2](fig2_levels.pdf)
*Figure 2: exam accuracy by skill and level across cycles.*

### 5.2 The adaptive loop does not beat the plain loop

**Table 2. C2 minus C4.**

| measure | C2 - C4 (95% CI) |
|---|---|
| exam accuracy, cycle 8 | +1.6 pt (-1.1, +4.2) |
| unseen accuracy, cycle 8 | -0.5 pt (-3.2, +1.8) |
| cumulative efficiency ratio - 1 | -2.1% (-11.8%, +8.5%) |
| billed cost per 8-cycle run | +$0.28 (+0.18, +0.38) |

**The pre-registered threshold of at least 20% fails,** and the interval excludes it.

**On the exam, C2 led C4 in every cycle,** by 0.7 to 2.7 points. Only one of eight per-cycle intervals excludes zero (cycle 5, +2.7; uncorrected).

**C2 cost about 8% more per run.** Its curriculum moved roughly twice C4's study budget onto level-4 problems, which take longer to generate and train on. At cycle 8, C2 led on level-4 items by +5.3 points in algebra and +4.0 in code. This comparison was not pre-registered, and its five-seed intervals include zero.

**Because the gate never rejected (Section 5.5), the contrast is in effect between adaptive and uniform level allocation.**

![Figure 3](fig3_c2_minus_c4.pdf)
*Figure 3: C2 minus C4 exam accuracy by cycle, with per-seed lines.*

### 5.3 Transfer is small

**Table 3. Gain on unseen families at cycle 8** (base 0.603). Intervals resample families and items; the first row also shows the item-only interval.

| | C2 | C4 |
|---|---|---|
| pooled (item-only CI) | +2.4 pt (-0.1, +5.1) | +2.9 pt (+0.5, +5.5) |
| pooled (family CI, pre-registered) | (-2.4, +7.3) | (-1.4, +7.4) |
| algebra families | -1.2 pt (-8.4, +5.5) | -0.3 pt (-6.1, +5.9) |
| code families | +6.1 pt (-0.5, +12.7) | +6.2 pt (-0.4, +12.3) |
| transfer gap (exam gain - unseen gain) | 27.7 pt (21.3, 33.9) | 25.6 pt (19.7, 31.4) |

**The pre-registered transfer threshold fails in both conditions,** as the pre-registration expected.

**What transfer there is comes from code.**
- Code families gain about 6 points. Item-level intervals exclude zero; family-level intervals just include it.
- Algebra families net to zero. Two of them (coins and ratio) decline by 9 to 15 points in both conditions, while one (travel) gains 14.
- Pooled transfer is robust to dropping any single family: leave-one-family-out estimates range from +1.3 to +3.8 points.

**Unseen accuracy is flat after cycle 1:** 0.631 at cycle 1 and 0.628 at cycle 8 for C2. Cycles 2 to 8 add about 15 exam points and no unseen points, so the transfer gap widens with every cycle.

![Figure 4](fig4_unseen_families.pdf)
*Figure 4: per-family unseen gain at cycle 8, both conditions.*

### 5.4 Anchors and retention

**Table 4. Change from base to cycle 8 on public anchors** (200 items each).

| | C2 | C4 |
|---|---|---|
| GSM8K (base 0.730) | -0.1 pt (-4.3, +4.3) | -0.8 pt (-5.4, +3.6) |
| MBPP (base 0.495) | +2.0 pt (-2.1, +6.3) | -0.2 pt (-4.3, +4.0) |

**About 30 points of in-distribution gain moved neither benchmark detectably.** The anchors have 200 items each, so changes of 4 to 5 points cannot be excluded.

**Retention passes, but tells us little.** Retention is the development score relative to the model accepted at cycle 1. It is 1.17 (1.13, 1.22) for C2 and 1.15 (1.12, 1.19) for C4 at cycle 8, which passes the pre-registered 95% threshold. Because it is measured on the families being practised, rising accuracy makes it easy to pass, and it says nothing about forgetting elsewhere.

### 5.5 The gate never fired

**The gate never rejected in 40 decisions across five seeds.**
- The largest development-set drop against the last accepted adapter was 1.3 points.
- No candidate dropped by more than 2 points, and no interval lay wholly below zero.
- The median interval half-width was 2.0 points. The pre-registered detection limit is about 2.5 to 3.5 points.
- C4, which has no gate, also showed no drop in the seed mean between consecutive cycles.

**What this shows is about the recipe, not the gate.** Retraining from base on a stratified, capped pool of verified traces did not produce regressions the gate could see. The gate's value under regression, and its cost when it fires, remain untested.

### 5.6 What the study cost

![Figure 5](fig5_frontier.pdf)
*Figure 5: cumulative billed dollars against exam accuracy, both conditions.*

**Each 8-cycle run cost $3.83 (C2) and $3.54 (C4) billed,** including its share of base evaluation.

**Cycles 6 to 8 took 36% of each run's dollars** and delivered 6% (C2) and 10% (C4) of the exam gain.

**Evaluation of the three 600-item sets made up about a third of each cycle's cost.**

**The whole project cost $42.77 billed**, split as follows:

| item | billed cost |
|---|---|
| pilot | $2.75 |
| smoke test | $2.00 |
| main-run pods, including two stopped launches, setup, extraction and idle time | $38.02 |

The runner-logged cost of the ten completed main runs was $30.46.

## 6 Discussion

**Why efficiency decays.** Three observations point to the generator, not the learner, as the binding constraint.
1. The study pass rate rises from 59% at cycle 1 to 86% (C2) and 90% (C4) by cycle 8. Most new traces solve problems the model already solves.
2. The pool cap binds from cycle 2, so later cycles retrain on a fixed-size sample of an increasingly redundant pool.
3. Evaluation is a fixed cost, so as gains shrink, efficiency falls even faster.

None of these was isolated experimentally. Attributing saturation to its causes needs ablations this study did not run.

**What the null comparison means.** A failure-weighted curriculum moves budget to hard problems and may help there a little. That shift is not enough to change total efficiency, and it costs more per cycle. A gate tuned to catch drops of several points is inert under a recipe that does not produce such drops. It would add cost only in the regime where it is needed, which this study did not reach.

**What transfer means.** Verifier-filtered self-training on a synthetic generator mainly teaches the generator. The code-family gain suggests some reusable skill at operating on lists; the algebra declines suggest that template-specific habits can hurt related problems.

**For claims of recursive self-improvement,** the practical lesson is to report three things:
1. the cost per unit of improvement and its trajectory, not only the endpoint;
2. transfer as a co-primary outcome;
3. the expectation of decay unless something brings genuinely new problems into the loop.

## 7 Limitations

- **One model at one scale.** We tested a single 1.5B instruction-tuned model, trained with LoRA only. Larger models, full fine-tuning or reinforcement learning may behave differently.
- **Synthetic benchmark.** Both skills come from procedural generators with deterministic verifiers. The unseen families are close relatives of the practised ones. The results do not establish behaviour on natural task distributions.
- **No C3 and no gate-only arm.** There is no budget-matched fixed-curriculum condition and no condition with the gate alone, so we cannot attribute effects to the gate as distinct from the curriculum. Because the gate never fired, this run cannot say how either mechanism behaves under regression.
- **Eight cycles and five seeds.** Late-cycle efficiency is indistinguishable from zero. A longer run could show further plateau or slow drift, and we cannot tell which.
- **Budget changed mid-run.** The cap was raised during the run. The decision is documented with what had been observed at the time.
- **Cost depends on the provider.** Dollar figures reflect one provider's pricing for one GPU type.
- **Anchors are small.** With 200 items each, drops of up to 4 to 5 points on public benchmarks cannot be excluded.
- **No independent reimplementation.** The same codebase produced the data and the analysis. One reporting defect was found and corrected (Section 4); others may remain.

## 8 Conclusion

Under a hard budget, a small model trained on its own verified solutions improved quickly on the problems it practised and barely at all elsewhere. Each additional point cost more than the last. An adaptive curriculum with a regression gate was no more efficient than plain iteration, and the gate was never needed.

These are negative results for the hypothesis that such loops compound. They are positive results for a protocol that can show whether a loop compounds, for about forty dollars.

## Reproducibility

Pre-registration with amendments, configurations, hash-chained ledgers, item-level evaluation files and analysis code will be released on acceptance.

## References

- Biderman, D. et al. LoRA learns less and forgets less. TMLR, 2024. arXiv:2405.09673.
- Chen, Z. et al. Self-play fine-tuning converts weak language models to strong language models (SPIN). ICML, 2024. arXiv:2401.01335.
- Chen, et al. Self-evolving curriculum for LLM reasoning (SEC). 2025. arXiv:2505.14970.
- Feng, Y. et al. Beyond model collapse: scaling up with synthesized data requires verification. ICLR, 2025. arXiv:2406.07515.
- Gerstgrasser, M. et al. Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data. 2024. arXiv:2404.01413.
- Gulcehre, C. et al. Reinforced self-training (ReST) for language modeling. 2023. arXiv:2308.08998.
- Hu, S., Lu, C., Clune, J. Automated design of agentic systems. ICLR, 2025. arXiv:2408.08435.
- Hu and Tang. Winner's curse in self-improvement loops. 2026. arXiv:2610.09239.
- Huang et al. Sealed out-of-loop judges for self-improvement. 2026. arXiv:2611.33794.
- Liu et al. Task-centric theory of iterative self-improvement. ICML, 2026. arXiv:2602.10014.
- Pioneer Agent. 2026. arXiv:2604.09791.
- Prabhu, A. et al. Computationally budgeted continual learning: what does matter? CVPR, 2023. arXiv:2303.11165.
- R-Zero: self-evolving reasoning LLM from zero data. ICLR, 2026. arXiv:2508.05004.
- Shumailov, I. et al. AI models collapse when trained on recursively generated data. Nature, 2024.
- Singh, A. et al. Beyond human data: scaling self-training for problem-solving with language models (ReST-EM). TMLR, 2024. arXiv:2312.06585.
- Song, Y. et al. Mind the gap: examining the self-improvement capabilities of large language models. ICLR, 2025. arXiv:2412.02674.
- Sundaram et al. SOAR. 2026. arXiv:2601.18778.
- Surina et al. Waiting for Gödel. 2026. arXiv:2612.06167.
- Wang and Kong. LDV-RSI. 2026. arXiv:2611.40944.
- Wang, Y. et al. Self-Instruct. ACL, 2023. arXiv:2212.10560.
- Yin, X. et al. Gödel Agent. ACL, 2025. arXiv:2410.04444.
- Yuan, W. et al. Self-rewarding language models. ICML, 2024. arXiv:2401.10020.
- Zelikman, E. et al. STaR: bootstrapping reasoning with reasoning. NeurIPS, 2022. arXiv:2203.14465.
- Zelikman, E. et al. Self-taught optimizer (STOP). COLM, 2024. arXiv:2310.02304.
- Zhang, J. et al. Darwin Gödel Machine. ICLR, 2026. arXiv:2505.22954.
- Zhao, A. et al. Absolute Zero. NeurIPS, 2025. arXiv:2505.03335.
- Zweiger, A. et al. Self-adapting language models (SEAL). NeurIPS, 2025. arXiv:2506.10943.
