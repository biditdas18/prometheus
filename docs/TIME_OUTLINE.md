# TIME 2027 manuscript outline (anonymised draft)

For anonymous submission: no author names, affiliations, repository links or hardware ownership details in the manuscript. Code and data are "available on acceptance". Every number below comes from `docs/RESULTS_MAIN.md`. Bracketed items are blocked on the per-item files or the billed total.

## Working title

Diminishing Returns at Five Dollars: a Pre-registered Measurement of Learning Efficiency in Iterated Self-Training of a Small Language Model

Alternative: What Does Each Point Cost? Saturation and Transfer in Verifier-Filtered Self-Training under a Hard Budget

## Abstract (about 200 words; it must name both primary results)

- **Question:** how does learning efficiency (capability gained per dollar) evolve across cycles when a 1.5B model trains on its own verifier-confirmed solutions under a hard dollar cap?
- **Design:** pre-registered with two dated amendments; 5 seeds; an adaptive loop (failure-weighted curriculum, regression gate, quarantine) against plain iterated rejection-sampling fine-tuning; 8 cycles; sealed exams; all-in billed cost.
- **Result 1:** in-distribution exam gains of about 30 points, with efficiency falling more than tenfold. Cycle 1 gives half the gain, and the marginal cost per point rises 13 to 25 times by cycles 6 to 8.
- **Result 2 (co-primary):** transfer to held-out families is about +2.5 points pooled and not distinguishable from zero across families. Public benchmarks do not change detectably.
- **Result 3:** the adaptive loop does not beat the plain loop on efficiency (-2%, 95% CI -16% to +12%). The gate never fired in 40 decisions.
- **Framing:** a negative result on accelerating self-improvement, with a reproducible cost ledger.

## 1. Introduction

- Motivation: claims of self-improving systems rarely report cost per unit of improvement, or how it changes over iterations.
- Question and hypothesis: efficiency could grow, stay flat or decay. Accelerating growth was treated as a hypothesis to reject, not a goal.
- Contributions:
  1. a pre-registered, budget-capped measurement protocol with an append-only, hash-chained cost and decision ledger;
  2. eta_t curves with seed-level intervals in three cost units;
  3. a transfer measurement against held-out families and public anchors;
  4. a null result for an adaptive curriculum with gate against plain iterated rejection sampling;
  5. an honest account of the protocol's failures and amendments.

## 2. Related work (short; positions the result, claims no novelty for the loop)

- Verifier- or reward-filtered self-training: STaR, ReST and ReST-EM, RFT, expert iteration, Self-Instruct, Self-Rewarding, SPIN.
- Recursive self-improvement systems: Voyager, STOP, ADAS, Godel Agent, Darwin Godel Machine.
- Model collapse and training on synthetic data; continual learning and forgetting; curriculum controllers.
- Compute-optimal and budgeted training; the measurement-practice literature (pre-registration in ML, seed variance).
- The gap we address: a cost-normalised, multi-seed, pre-registered measurement of how efficiency changes across iterations, not a new method. Cite from `docs/LITERATURE_REVIEW.md`; say plainly that the loop itself is standard.

## 3. Setup

- Model: Qwen2.5-1.5B-Instruct, LoRA rank 16, retrained from base each cycle.
- Tasks: two procedurally generated skills (algebra word problems; list-transformation code), 4 levels each, with deterministic verifiers (numeric match; sandboxed unit tests).
- Cycle: sample fresh problems (800, 4 attempts at temperature 0.7); keep verifier-confirmed traces (at most 2 per problem); add them to the accumulated pool; draw a stratified pool capped at 1,500; train; evaluate.
- Conditions:
  - C0: frozen.
  - C4: uniform levels, every adapter accepted.
  - C2: allocation by previous-cycle failure rate with a 10% floor, a dev-set gate (reject if the drop exceeds 2 points and the 95% interval lies below zero), and quarantine of rejected traces.
- Evaluation, all fixed and sealed:
  - practised exam, 600 items (headline C_t);
  - dev set, 600 items (gate);
  - unseen families, 640 items, 8 per skill;
  - GSM8K and MBPP, 200 items each, before and after only.
- Cost: R_t is generation plus training plus evaluation, in billed dollars, GPU-hours and tokens. Failed launches and idle time are counted in the project total and kept out of R_t.
- Budget and safety: per-pod and project dollar guards with a projection stop; the learner cannot touch evaluation, verifiers, budget or ledger.

## 4. Pre-registration and deviations (its own section, not a footnote)

- Frozen plan and date. Amendment 1: gate, curriculum floor, pool cap, retention definition, smoke.
- Amendment 2: the cap was raised from $35 to about $42 after a measured $6.74 per-pod projection. It records what outcomes had been seen at decision time, and was committed after the run and before analysis.
- One dev item was replaced after a disjointness assertion stopped the first launch.
- A ledger defect: unseen gains were paired by non-unique id. It was corrected in analysis and affected no decision.
- The smoke ran with Hub kernels and the main run without them.

## 5. Results

- 5.1 Efficiency curve (Figure 1, Table 1): eta_t per cycle, both conditions, seed intervals; cumulative efficiency; the same shape per GPU-hour and per token.
- 5.2 Saturation forms (Table 2): out-of-sample test error for exponential, logistic and power law. Conclusion: concave and decaying, with the form not identified.
- 5.3 Level breakdown (Figure 2): gains on levels 1 and 2 hit the ceiling by cycle 2; levels 3 and 4 keep rising, which shows the slowdown is not only a ceiling effect.
- 5.4 C2 against C4 (Figure 3, Table 3): exam difference by cycle, cost difference, efficiency ratio, and per-seed lines. The 20% threshold fails.
- 5.5 Transfer (Figure 4, Table 4):
  - unseen score by family;
  - code families up and algebra families net zero (coins and ratio down);
  - family bootstrap and leave-one-family-out;
  - the transfer gap;
  - the unseen curve flat after cycle 1.
- 5.6 Anchors and retention (Table 5): no detectable change on GSM8K or MBPP; retention passes but is uninformative.
- 5.7 The gate (short paragraph and Table 6): 40 decisions, 0 rollbacks; the largest drop was 1.3 points against a detection limit of about 2.5 to 3.5. The gate is untested here; the finding is that this recipe did not regress.
- 5.8 Dollar frontier (Figure 5): cumulative billed dollars against C_t per condition, plus the project-level accounting including failures.

## 6. Discussion

- Why efficiency decays: the generator's practised families saturate (study pass rate rises from 59% to 86 to 90%), each cycle adds mostly redundant traces, and fixed evaluation overhead takes about a third of each cycle's cost.
- What the null C2-against-C4 result means: a failure-weighted curriculum moves budget to the hard levels and helps there a little (+4 to 5 points on level 4, not significant), but not enough to change total efficiency. The gate adds cost only when it fires.
- Transfer: verifier-filtered self-training on a synthetic generator teaches the generator. Here that means the families, plus some reusable list-operation skill on code.
- Implications for claims of recursive self-improvement: report cost per point and its trajectory; report transfer as co-primary; expect decay without a mechanism that brings in genuinely new problems.

## 7. Limitations (state each plainly)

- One model (1.5B), one model family, LoRA only, 8 cycles, 5 seeds.
- Two synthetic skills with a procedural generator; the unseen families are close relatives.
- The gate and quarantine were never exercised; there is no C3 (budget-matched fixed curriculum) or gate-only arm.
- The budget cap was raised during the run (documented); dollar figures depend on one cloud provider's pricing and one GPU type.
- Intervals are [seed-level with a conservative item term; hierarchical bootstrap pending].
- The exam sits near the ceiling on easy levels.
- Anchors have 200 items, so drops below about 5 points cannot be excluded.
- The ledger defect on unseen gains (corrected) shows the same code produced both the data and the analysis, with no independent reimplementation.

## 8. Conclusion

Large in-distribution gains, rapidly decaying efficiency, negligible transfer, and no benefit from the adaptive loop at matched budget. A cheap, reproducible protocol for measuring this.

## Figures

1. eta_t against cycle, C2 and C4, seed-mean lines with 95% seed bands, log y axis; inset with cumulative efficiency.
2. Exam score by level against cycle (8 small panels or 2 skills × 4 lines), C2 and C4.
3. C2 minus C4 exam difference by cycle with seed interval, plus 5 thin per-seed lines.
4. Unseen family gains at cycle 8 (16 families, dots with seed intervals, both conditions), with a pooled family-bootstrap bar.
5. Dollar frontier: cumulative billed dollars against exam C_t, both conditions, seed bands; marginal dollars per point annotated for cycles 1, 3 and 6 to 8.

## Tables

1. eta_t by cycle in dollars, GPU-hours and tokens (mean with seed 95% interval).
2. Saturation fits: parameters, fit RMSE, test RMSE, grid-edge flags.
3. Pre-registered thresholds: efficiency +20% (failed, -2%), retention 95% (met, 1.17), unseen CI excluding zero (failed), each with its interval.
4. Transfer: pooled and per-skill unseen gain, family bootstrap, LOFO range, transfer gap.
5. Anchors and retention.
6. Gate decisions: count, rollbacks, smallest diff, median interval half-width, detection limit.
7. Cost accounting: per-phase cost per cycle; project total including pilot, smoke, failed launches, repeated cycle and idle time [billed total pending].

## Appendix

Generator families and verifiers; exact configs; ledger schema and hash chain; the amendments in full; failure log (jinja2, Hub kernels 429, masked exit code, duplicate prompt, projection stops); compute and carbon note.
