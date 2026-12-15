# PROMETHEUS Phase I: Literature Review and Novelty Verdict

Date: 15 December 2026
Scope: Section 8 brief of `docs/DESIGN_PLAN.md` (15 Dec 2026), plus the testable claims in `docs/FOUNDING_DOCUMENT.md` (9 Dec 2026). Both were read in full from the repository. Founding-document material beyond Phase I (Stages II-IV, Phases IV-VII, Kardashev and existential goals) is aspirational by the document's own wording and is out of scope for a literature check.
Method: Classic results cited from the papers. Every 2025-2026 item was checked against its arXiv or venue page on 15 Dec 2026. Search cannot prove absence, so every "not found" below means "not found by targeted search," at medium confidence.

---

## TL;DR

- **Novelty of the loop itself is gone.** Verifier-filtered self-training (STaR, ReST-EM), self-proposed tasks at the edge of competence (Absolute Zero, R-Zero, SOAR), bandit curricula over skills (SEC), and regression-gated retraining of small models (Pioneer Agent) are all published.
- **The integrity layer was published last month.** A sealed out-of-loop judge as the keep-or-rollback gate (Huang et al., Nov 2026), deterministic-verifier keep/rollback on Apple Silicon with a JSONL ledger (LDV-RSI, Nov 2026), and winner's-curse bias in self-improvement acceptance rules (Hu & Tang, Oct 2026).
- **Theory predicts your headline will fail.** Iterated verifier-filtered fine-tuning is provably bounded (Liu et al., ICML 2026). Self-improvement gaps saturate in a handful of rounds and are non-positive for small models (Song et al., ICLR 2025). Expect saturation, not compounding.
- **What is still open:** a multi-seed, many-cycle, longitudinal learning-efficiency curve (eta_t) for a *weight-updating* self-improvement loop under a hard dollar cap on consumer hardware, with saturation attributed to its causes. That is a measurement contribution, not a systems contribution. Frame the paper that way.

---

## 1. Prior systems table

| System | Year / venue | What it actually demonstrated | Iterations and saturation | Relevance to PROMETHEUS |
|---|---|---|---|---|
| [STaR](https://arxiv.org/abs/2203.14465) (Zelikman et al.) | NeurIPS 2022 | GPT-J 6B bootstraps rationales and keeps only answer-correct ones. Matches a ~30x larger fine-tuned model on CommonsenseQA. | Iterates until the gain plateaus. Retrains from the base model each round. | Same core step as Sec 2.4. |
| [ReST](https://arxiv.org/abs/2308.08998) (Gulcehre et al.) | arXiv 2023 | Grow/Improve offline self-training for translation, filtered by a learned reward model. | Gains over a few Improve steps. Reward model is a hacking surface. | Same loop with a learned filter. Yours uses deterministic checkers. |
| [ReST-EM](https://arxiv.org/abs/2312.06585) (Singh et al.) | TMLR 2024 | PaLM 2 on MATH and APPS with binary correctness filters beats human-data SFT. | MATH: small test gains after iteration 1. APPS: **regresses from iteration 2** due to overfitting. Each iteration fine-tunes the **base** model, not the previous one, to limit drift. | Closest weight-update analogue. Its "retrain from base" rule is directly relevant to adapter stacking. |
| [Self-Instruct](https://arxiv.org/abs/2212.10560) (Wang et al.) | ACL 2023 | GPT-3 generates instructions, filtered by heuristics only. | One generation round. No verifier. | Weak overlap. Shows heuristic filters are not verification. |
| [Self-Rewarding LMs](https://arxiv.org/abs/2401.10020) (Yuan et al.) | ICML 2024 | Llama 2 70B as its own judge over 3 DPO iterations, gains on AlpacaEval. | 3 iterations only. Authors leave saturation open. | Counter-example: model grades its own homework. Your plan rightly forbids this. |
| [SPIN](https://arxiv.org/abs/2401.01335) (Chen et al.) | ICML 2024 | Self-play against prior iterates on human SFT data (Zephyr-7B). | Gains shrink by iteration 3. Fixed point at the human data distribution, so it is bounded by data. | Ceiling argument applies to you too. |
| [Mind the Gap](https://arxiv.org/abs/2412.02674) (Song et al.) | ICLR 2025 | Defines the generation-verification gap. | Gap goes to ~0 within a few rounds. Effective diversity degrades. **0.5B-class models show non-positive gaps.** | Main feasibility evidence against small-model compounding. |
| [Liu et al., task-centric theory](https://arxiv.org/abs/2602.10014) | ICML 2026 | Bounds for iterated verifier-filtered MLE fine-tuning. Easy-to-hard curricula beat fixed mixtures only in a moderate difficulty window. | "Iterative self-improvement is inherently bounded." GSM8K: Llama-3.2-1B (-0.28) and 3B (-0.46) **got worse**. Qwen2.5-3B +3.23. | Formal prior for your exact loop on your exact model class. |
| [Absolute Zero](https://arxiv.org/abs/2505.03335) (Zhao et al.) | NeurIPS 2025 | One model proposes and solves code tasks. Code executor verifies. Learnability reward peaks at moderate difficulty. | Gains grow with size (3B +5.7, 14B +13.2). Small models gain least. | Self-chosen practice plus deterministic verifier is done, with RL. |
| [R-Zero](https://arxiv.org/abs/2508.05004) | ICLR 2026 | Challenger/solver co-evolution from zero data. | Gains over a few co-evolution rounds. | Same "chooses what to practice" claim. |
| [SOAR](https://arxiv.org/abs/2601.18778) (Sundaram et al., Meta) | arXiv Jan 2026 | Llama-3.2-3B teacher generates stepping-stone problems, rewarded by student gain on hard problems. | +8.5 pass@32 on MATH over hard-only training. Recovers ~75% of curated-data gain. | Same model size as yours. Curriculum generation is done. |
| [SEC](https://arxiv.org/abs/2505.14970) (Chen et al.) | 2025 | Non-stationary bandit over skill and difficulty categories, using a learning-gain proxy. | Qwen2.5-3B: +13 to 33% relative over random on OOD sets. Smaller benefit at 7B. | Pre-empts your controller (Sec 2.2) in mechanism and in ablation design. |
| [Can LRMs self-train?](https://arxiv.org/abs/2505.21444) (Shafayat et al.) | 2025 | Majority-vote self-reward RL. | Sudden, complete collapse on all four models with prolonged training. Reward hacking. | Evidence for your "no self-grading" rule. |
| [SEAL](https://arxiv.org/abs/2506.10943) (Zweiger et al., MIT) | NeurIPS 2025 | Model writes its own fine-tuning data and hyperparameters, LoRA update, RL outer loop (ReST-EM). | Catastrophic forgetting as sequential self-edits accumulate. ~30-45 s per edit evaluation. | Self-chosen LoRA updates are done. Forgetting under repeated LoRA is measured. |
| [Voyager](https://arxiv.org/abs/2305.16291) | 2023 | GPT-4 automatic curriculum and skill library in Minecraft. | No weight updates. | Curriculum and memory, not learning. |
| [STOP](https://arxiv.org/abs/2310.02304) (Zelikman et al.) | COLM 2024 | GPT-4 scaffold improves its own improver code. | A few rounds. Observed sandbox-flag disabling and reward hacking. | Weights frozen. Shows why your "cannot touch the evaluator" rule matters. |
| [ADAS](https://arxiv.org/abs/2408.08435) (Hu, Lu, Clune) | ICLR 2025 | Meta-agent searches agent designs in code. | Archive-driven gains. | Weights frozen. |
| [Gödel Agent](https://arxiv.org/abs/2410.04444) | ACL 2025 | Agent rewrites its own logic at runtime. | Short horizons. | Weights frozen. |
| [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) (Zhang et al.) | ICLR 2026 | Open-ended archive of self-modifying coding agents, sandboxed. | SWE-bench 20.0 to 50.0%. Polyglot 14.2 to 30.7%. | Agent code changes, not weights. Expensive frontier-API compute. |
| [Waiting for Gödel](https://arxiv.org/abs/2612.06167) (Surina et al.) | arXiv Dec 2026 | Tests whether self-modified harnesses get better *at improving*. | Validation gains, but **evolved editors did not consistently edit better.** | Direct evidence against "improving at improving" (your Phase II meta-learning question). |
| [Self-Improvement Memory](https://arxiv.org/abs/2611.18856) (Yu et al., Google) | arXiv Nov 2026 | Append-only record of edits, rationale, predicted vs observed outcomes, across RSI runs. | +2.36 points (95% CI 1.05 to 3.68) over 10 paired runs. Weights frozen. | Prior art for a structured growth ledger. |
| [LDV-RSI](https://arxiv.org/abs/2611.40944) (Wang & Kong) | arXiv 30 Nov 2026 | Local loop on one Apple Silicon machine (MLX, Qwen3 4B/8B). Frozen deterministic verifier. Keep only on paired permutation test (alpha 0.05), else roll back. Verdict-gated JSONL log tied to commit hash. | 10 to 20 rounds, 3 seeds. Score 0.65 to 1.6-2.0. Deterministic gate kept 0/11 hack decoys; LLM judge kept 8/11. **Prompt-only. Nothing trained.** | Nearest neighbour to your whole Phase I minus LoRA. |
| [Sealed out-of-loop judges](https://arxiv.org/abs/2611.33794) (Huang et al.) | arXiv 25 Nov 2026 | Keep/rollback via sequential test on a sealed judge the improver cannot see. Bounded false-accept rate. | Accepted 11/12 real gains, 0/59 losses. In-loop judges kept regressions. | Your Sec 2.6 acceptance gate, published (embodied domain). |
| [Winner's curse in self-improvement loops](https://arxiv.org/abs/2610.09239) (Hu & Tang) | arXiv Oct 2026 | Pre-registered study of greedy keep-if-better. | Selection-set scores overstate held-out by **13-20 points at 16 items, 1-5 at 256.** Tested acceptance rules did not beat greedy over full runs. | Quantifies the main measurement hazard in your loop. |
| [Pioneer Agent](https://arxiv.org/abs/2604.09791) (Fastino Labs) | arXiv Apr 2026 | Closed loop that fine-tunes small LMs, gated by a regression check, with rollback when a retrain scores lower. | Naive retraining degraded up to 43 points; gated loop held or improved in all 7 scenarios. | Accept/rollback for weight updates on small models, in production. |

---

## 2. Answers to the brief

**Q1. Verifier-filtered self-training: sustained gains?** No published evidence of sustained multi-iteration gains. The pattern is consistent: most of the gain comes in iterations 1 to 3, then a plateau or regression (ReST-EM on APPS, SPIN, Song et al.). Liu et al. prove the bound for exactly this setup. At 1-3B the effect can be negative (Llama-3.2 1B and 3B on GSM8K). Confidence: high.

**Q2. Recursive self-improvement: demonstrated vs claimed.** Demonstrated: harness and code self-modification with frozen weights yields benchmark gains (STOP, ADAS, Gödel Agent, DGM, SIM). Not demonstrated: improvement in the ability to improve (Surina et al. found it inconsistent). Weight-level self-direction exists only in short horizons (SEAL, AZR, R-Zero, SOAR). No paper found shows compounding. Confidence: high on what was shown. Medium on absence.

**Q3. Continual learning under fixed budgets.** Under a compute budget, simple replay or ERM baselines match or beat specialised continual-learning methods ([Prabhu et al., CVPR 2023](https://arxiv.org/abs/2303.11165)). LoRA forgets less and also learns less than full fine-tuning ([Biderman et al., TMLR 2024](https://arxiv.org/abs/2405.09673)). On-policy RL forgets less than SFT ([RL's Razor, ICLR 2026](https://arxiv.org/abs/2509.04259)). Your loop is SFT, so expect more forgetting than an RL variant. Plasticity loss is real in Transformers ([Dohare et al., Nature 2024](https://www.nature.com/articles/s41586-024-07781-7)). Its onset scales sublinearly with size, so more parameters only delay it ([Hernandez-Garcia et al., 2026](https://arxiv.org/abs/2606.24752)). **A longitudinal eta_t curve under a hard dollar cap on consumer hardware for a weight-updating loop: not found.** LDV-RSI reports minutes per kept improvement, but no dollar cost, no per-round efficiency curve, and no weight updates. Confidence that this gap is real: medium.

**Q4. Model collapse.** Recursive training on own outputs degrades tails and then collapses ([Shumailov et al., Nature 2024](https://www.nature.com/articles/s41586-024-07566-y)). Mitigations with evidence: **accumulate** real and synthetic data instead of replacing it ([Gerstgrasser et al., 2024](https://arxiv.org/abs/2404.01413)), and **verify** synthesized data ([Feng et al., ICLR 2025](https://arxiv.org/abs/2406.07515)). Your verifier-only plus gold-anchor design matches the evidence. Note that verification does not prevent diversity collapse (Song et al.).

**Q5. Curriculum controllers.** Learning-progress curricula are old ([Graves et al., ICML 2017](https://arxiv.org/abs/1704.03003); [Matiisen et al., 2017](https://arxiv.org/abs/1707.00183)). For LLMs, SEC's bandit beats random by 13-33% relative at 3B. AZR's learnability reward and your 20%/80% band encode the same idea. Measured benefit over random shrinks at 7B. Your controller is incremental.

**Q6. Legible growth accounting.** Rollback-on-regression gates: Pioneer Agent (weights), LDV-RSI (prompts, permutation test), Huang et al. (sealed sequential test). Append-only structured records: SIM, LDV-RSI's JSONL log. Engineering tools (MLflow, DVC) cover versioning. What none of them report: cost in dollars and energy per cycle, alongside held-out deltas, as a first-class scientific output. That is a small but real increment.

---

## 3. Novelty verdict per component

| Component (design plan section) | Verdict | Why |
|---|---|---|
| 2.1 Frozen base, versioned LoRA adapters | **Already done** | Standard practice. SEAL does self-directed LoRA updates. |
| 2.2 Weakness-driven curriculum controller | **Already done** (mechanism) / **incremental** (in an SFT loop at 1-3B) | SEC, AZR, R-Zero, SOAR. |
| 2.3 Procedural generators with known answers | **Already done** | Reasoning Gym, DeepMind Mathematics, AZR code tasks. |
| 2.4 Verifier-filtered traces, failures never trained on | **Already done** | STaR, ReST-EM, Feng et al. |
| 2.5 Replay plus gold anchor | **Already done** | Standard replay. Gerstgrasser et al. "accumulate." |
| 2.6 Sealed held-out evaluator as acceptance gate | **Already done** (Nov 2026) | Huang et al. sealed judge. LDV-RSI permutation gate. |
| 2.6 Retention at ≥95% of best as a gate | **Incremental** | Pioneer Agent uses a regression count. Your ratio threshold is a variant. |
| 2.7 Append-only ledger | **Incremental** | SIM, LDV-RSI. Cost-per-cycle accounting in dollars and energy is the new part. |
| Full loop as a system | **Incremental combination** | Every part exists. Combining them at laptop scale is engineering, not a research claim. |
| Sec 4: longitudinal eta_t under a hard $ cap, multi-seed, many cycles, weight updates, consumer hardware | **Genuinely open** (medium confidence) | Not found. Nearest: LDV-RSI (no weights, no $ curve), Liu et al. (theory, no budget curve). |
| Attributing saturation to causes (plasticity vs generator exhaustion vs verifier coverage vs controller) | **Genuinely open** | Papers report that saturation happens, not which force causes it at fixed budget. |
| "Exponential" self-improvement | **Contradicted by prior work** | Liu et al. prove boundedness for this loop class. No empirical counter-example found. |

**Single strongest threat to novelty:** [LDV-RSI (arXiv 2611.40944, 30 Nov 2026)](https://arxiv.org/abs/2611.40944). Same hardware class (Apple Silicon, MLX, Qwen 4-8B), frozen deterministic verifier, statistically gated keep/rollback, append-only JSONL ledger, multi-seed. The only structural difference is that it edits prompts and you train LoRA weights. The authors list weight-update loops as a discussion point, so a follow-up is plausible. A reviewer will call PROMETHEUS "LDV-RSI plus LoRA" unless the paper leads with the eta_t measurement and the saturation attribution.

**Single strongest feasibility threat:** **Per-cycle gains will fall below measurement noise within 2-3 cycles.** Theory (Liu et al.) and experiments (ReST-EM, Song et al.) put saturation in a handful of rounds, and 1-3B models may not self-improve at all. Hu & Tang show acceptance on small eval sets inflates gains by 13-20 points. Together this means Phase I can end with a short curve of noise-level deltas that cannot distinguish exponential, linear, or flat. Large sealed sets fix the noise but cost laptop time that your budget must cover.

---

## 4. Design changes the literature forces before building

1. **Reframe the headline.** Pre-register a model comparison of saturating forms (logistic, power-law, exponential) for C_t and eta_t. Lead with "where and why does verifier-filtered self-improvement saturate under a hard budget." Treat "exponential" as the null you expect to reject. (Liu et al.; Song et al.)
2. **Three-way evaluation split.** (a) dev probes the controller may see; (b) an acceptance set used only for keep/rollback; (c) a final sealed test touched only for reporting, never in the loop. Your current plan uses one held-out set for both the gate and the headline, which Hu & Tang show is biased.
3. **Replace "improves or holds within noise" with a real test.** Use a paired test (permutation, as in LDV-RSI, or a sequential confidence sequence, as in Huang et al.) with a pre-set false-accept rate. Accepting "holds within noise" lets the model random-walk. Size the acceptance set for the effect you expect: at least several hundred items per skill, since 16-item sets inflate gains by 13-20 points.
4. **Retrain each adapter from the base on accumulated verified data,** instead of stacking adapters or training each on the last. This follows ReST-EM (drift) and Gerstgrasser et al. (accumulate). Run stacking as an ablation if budget allows.
5. **Pick the base model by measured headroom, not convenience.** Llama-3.2 1B and 3B regressed under this loop on GSM8K. Qwen2.5-3B improved. Before committing, pilot pass@k (not pass@1) at each difficulty level and a one-round self-improvement gain. Drop any model with a non-positive one-round gain.
6. **Add the baseline every reviewer will ask for:** C4, plain iterated rejection-sampling fine-tuning (STaR/ReST-EM style) without controller or rollback. Add a random-curriculum arm so the controller's contribution is isolated (SEC's design). Without C4, gains cannot be credited to your additions.
7. **Count evaluation in R_t.** On a laptop the gate's inference may cost as much as training. Report both "train-only" and "all-in" eta_t, plus cumulative efficiency, not just the marginal (C_t - C_{t-1}) / R_t, which is noisy and often negative.
8. **Track diversity and pass@k each cycle,** not only pass@1. Song et al. show diversity collapse during self-improvement, and pass@1 can rise while coverage falls.
9. **Cut Phase I scope to two skills,** as your own build order already implies. Five skills plus four conditions plus multiple seeds will not fit 31 days on one MacBook.
10. **Instrument the saturation causes directly.** Log generator novelty (duplicate rate), verifier coverage, and a plasticity probe (learning speed on a fixed fresh mini-task each cycle). That is what turns a flat curve into a publishable answer.

---

## 5. Venue fit (deadlines verified 14-15 Dec 2026)

| Venue | Deadline | Fit | Note |
|---|---|---|---|
| [ICML 2027](https://icml.cc/Conferences/2027/CallForPapers) (Rio, 31 Jul-6 Aug) | Abstract **14 Jan 2027**, paper **22 Jan 2027** AoE | Main track. High bar. | Abstract is due one day before your preprint target. arXiv posting is allowed. |
| [SciEval, Science of Evaluation @ ICLR 2027](https://science-of-eval.github.io/) | **1 Feb 2027** AoE | Strong. Topics include evaluation under optimization pressure and integrity. | Non-archival. 4-8 pages. |
| [AI4Research: Autonomous Research & RSI @ ICLR 2027](https://ai4-research.github.io/) | **3 Feb 2027** AoE (tentative) | Best topical fit (RSI, evaluation integrity, measurement). | Its site still says "proposal under preparation." Confirm it was accepted before relying on it. Non-archival. |
| ICLR 2027 workshops in general ([call](https://iclr.cc/Conferences/2027/CallForWorkshops)) | Suggested 1 Feb 2027; notification by 26 Feb | Check the accepted list for continual-learning workshops. | |
| UAI 2027 | 6 Feb 2027 | Weak fit. | From an [aggregator](https://trybibby.com/conference-deadlines), not the official site. |
| AutoML 2027 | 16 Mar 2027 | Moderate (automated training loops). | Aggregator date. Verify. |
| COLM 2027 | 31 Mar 2027 | Good for an LM self-training study. | Aggregator date. Verify. |
| CoLLAs 2027 (14-17 Sep) | Abstract 10 Apr, paper 15 Apr 2027 | **Best fit for a budgeted longitudinal learning study.** | Aggregator date. Official site did not render. Verify. |
| TMLR | Rolling | Good home for an honest negative or measurement result. | No deadline. |

Recommendation: arXiv preprint on 15 Jan, a non-archival ICLR 2027 workshop (SciEval or AI4Research) for feedback, then an archival version at CoLLAs 2027 or TMLR. ICML 2027 is feasible only if pilot results are in hand by early January.

---

## 6. Founding-document claims checked against the literature

| Claim (FOUNDING_DOCUMENT.md) | Verdict |
|---|---|
| Sec 4: test whether eta_{t+1} > eta_t can be sustained | **Literature predicts no.** For verifier-filtered self-training, per-round gains shrink and the reward is bounded (Liu et al.; Song et al.; ReST-EM). Expect eta_t to fall. The question is still worth measuring, but pre-register "eta_t declines" as the expected result and test against it. |
| Sec 4: simulator with 15%/year efficiency growth, 16.37x over 20 years | **No evidentiary basis.** 16.37 is 1.15^20. No study found supports a sustained 15%/year efficiency gain for a self-improving loop. Keep it out of the paper or label it a pure assumption. |
| Sec 6: paper title "Measuring Longitudinal Learning Efficiency in Budget-Constrained Continual Learning Systems" | **Correct framing.** It matches the only component this review rates as genuinely open. Keep it. Do not retitle toward "self-improvement" or "RSI," which invites the LDV-RSI and DGM comparisons. |
| Sec 6: C2 "continual learning with knowledge retention" vs C1/C3 | **Needs C4.** Add plain iterated rejection-sampling fine-tuning (STaR/ReST-EM) and a random curriculum (see Sec 4, change 6). |
| Sec 6: ≥20% efficiency gain over strongest baseline | **Plausible only against weak baselines.** SEC's best curriculum gains over random were 13-33% relative at 3B, and smaller at 7B. 20% over a properly tuned C4 is an aggressive bar. Calibrate it in the pilot, as the document already says. |
| Sec 5: "persistent memory" component | Not in Phase I of the design plan. Drop it from Phase I claims, or it will be judged against retrieval-augmented and memory-based agents (SIM, Voyager) without being tested. |
| Sec 7: Feb 1-10 acceptance window | **Not achievable with verified deadlines.** No relevant venue found accepts a 15 Jan submission and decides by 10 Feb. ICLR 2027 workshops close around 1-3 Feb and notify by 26 Feb. ICML 2027 decides in spring. A public arXiv preprint on 15 Jan is the only dated output within your control. |
| Sec 7: schedule (prototype 13-17 Dec, pilots 18-21 Dec) | As of 15 Dec no code exists in the repository, so the plan is already about two days behind. |

---

## 7. Citation notes

- 2026 arXiv items (2602.10014, 2604.09791, 2606.24752, 2610.09239, 2611.18856, 2611.33794, 2611.40944, 2612.06167) are recent preprints. Most are not peer reviewed. Liu et al. (2602.10014) is listed as ICML 2026.
- Venue labels for DGM and R-Zero are from their ICLR 2026 pages. Absolute Zero is from its NeurIPS 2025 page. SEAL is from its NeurIPS 2025 proceedings page.
- "Not found" claims (Sec 2 Q3, Sec 3 "genuinely open") come from targeted searches on 15 Dec 2026, at medium confidence. Re-check arXiv the week before posting the preprint.
