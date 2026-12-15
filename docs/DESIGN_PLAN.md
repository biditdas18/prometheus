# PROJECT PROMETHEUS — Full Design Plan

Founder: Bidit Das
Date: December 15, 2026
Phase I deadline: January 15, 2027
Status: Design plan for literature verification, then build

## 0. The one-sentence design

PROMETHEUS is a bounded, self-improving learning system: a small open-weight model that, inside a sandbox with a fixed compute budget, repeatedly chooses what to practice next, generates or retrieves study material, trains itself with LoRA, is tested by independent held-out verifiers it cannot see or edit, keeps only changes that measurably help, rolls back changes that hurt, and writes every step into a legible growth ledger. The founder does not teach it lesson by lesson. The founder sets the constitution, the budget, the evaluation, and the kill switch, then watches the measured growth curve.

Exponential growth is the hypothesis under test, never a target the system is rewarded for faking. If the curve is linear, flat, or negative, that is the result, and it gets published as-is.

## 1. What "improve itself without my intervention" concretely means

Autonomous within bounds, not unbounded. The system may, without asking:

1. Pick the next skill to practice from a fixed skill graph, based on its own measured weaknesses.
2. Generate practice problems, or retrieve material from an approved offline corpus and, in later phases, an approved internet allowlist.
3. Attempt problems, verify answers with deterministic checkers, and keep only verified-correct traces as training data.
4. Run a LoRA training cycle inside its compute budget.
5. Evaluate itself on development tasks, compare against its previous checkpoint, and accept or roll back the update.
6. Update its own curriculum priorities, difficulty, and study strategy from the results.
7. Log everything: what it studied, what it spent, what changed, what improved, what regressed.

The system may never, at any phase, without explicit founder approval:

1. Modify its own evaluation code, held-out tests, verifiers, budget limits, or this constitution.
2. Spend money, rent compute, or access the open internet beyond the approved allowlist.
3. Copy itself outside the sandbox, contact people, or take real-world actions.
4. Edit or delete its growth ledger. The ledger is append-only.
5. Change its own reward definition. Growth is measured by instruments it does not control.

This separation is the core safety and scientific-integrity design: the learner proposes, the verifier disposes, the ledger remembers, the founder governs.

## 2. Architecture

Seven components, deliberately boring technology, each independently testable.

### 2.1 Base model (the flame)
- Open-weight 1-3B instruct model, run locally on MacBook M4 Pro via MLX-LM.
- Candidate class: Qwen2.5 / Qwen3 small instruct, Llama 3.2 3B. Final pick after literature and pilot checks for license, MLX support, and baseline headroom (not already saturated on the test skills, not so weak it cannot produce verified traces).
- The base weights stay frozen. All learning lives in versioned LoRA adapters, so every stage of growth is a file that can be diffed, rolled back, or deleted.

### 2.2 Skill graph and curriculum controller (the teacher it carries inside)
- A fixed graph of skills with prerequisites, Phase I scope: arithmetic, algebra word problems, logical reasoning, code with unit tests, reading comprehension with extractive answers. All chosen because answers are machine-verifiable.
- The controller tracks per-skill measured accuracy and uncertainty, and picks the next study target by expected learning gain: weak enough to have headroom, strong enough that verified successes are reachable. This is the zone where self-generated training data actually teaches.
- Difficulty adapts: if pass rate is above ~80%, raise difficulty; below ~20%, lower it or step back to a prerequisite.

### 2.3 Study material engine (where lessons come from)
Three sources, in order of trust:
1. Procedural generators: code that creates unlimited fresh problems with known answers (arithmetic, algebra, logic puzzles, code tasks with tests). Zero contamination risk, perfect labels. Phase I backbone.
2. Approved offline corpus: textbooks, documentation, and datasets with clear licenses, chunked into the persistent memory store for retrieval.
3. Internet retrieval (later phase, founder-approved allowlist only): the system reads, summarizes into its memory with source citations, and any claim it wants to train on must still pass a verifier or be marked unverified and excluded from training.

Self-generated problems are allowed only when a deterministic verifier can check the answer. The model never grades its own homework for training purposes.

### 2.4 Solver and trace filter (learning from its own verified successes)
- For each study batch, the model attempts problems multiple times at varied temperature.
- Only attempts that pass the verifier become training traces, deduplicated, length-capped, and balanced across skills.
- Failed attempts are logged for curriculum decisions but never trained on as if correct. This is the main defense against model collapse and self-deception.
- A small fraction of human-written or corpus gold examples is mixed in every cycle as an anchor against drift.

### 2.5 Trainer (the growth step)
- LoRA fine-tuning on the verified traces, MLX-LM on the MacBook, fixed token and step budget per cycle.
- Each cycle produces a candidate adapter. Candidate is evaluated before it is allowed to replace the current one.
- Replay: every cycle's training mix includes a slice of earlier skills, so new learning does not erase old learning. Retention is measured, not hoped for.

### 2.6 Independent evaluator (the instrument it cannot touch)
- Held-out test sets per skill, generated from separate seeds and templates the study engine never uses, stored outside the sandbox the learner can write to.
- Deterministic scoring only in Phase I: exact answer, unit tests, formal checkers. No LLM judge for headline claims.
- Measures per cycle: per-skill accuracy, retention on old skills, generalization on unseen task variants, calibration of its own confidence where elicited.
- Acceptance rule, pre-registered: a candidate adapter is kept only if held-out capability improves or holds within noise AND retention stays at or above 95% of the best previous score. Otherwise automatic rollback to the previous adapter, and the failure is logged with its data.

### 2.7 Growth ledger and resource accountant (legible growth)
Append-only log, one entry per cycle:
- Timestamp, cycle number, adapter version hash, parent version.
- What was studied, how many problems, pass rate, how many verified traces.
- Compute spent: wall-clock, tokens, estimated energy, dollars against the $10/day cap.
- Held-out scores before and after, per skill, retention, generalization.
- Decision: accepted or rolled back, and why, in plain language.
- The headline curve: capability C_t and learning efficiency eta_t = capability gained / resources consumed, plotted per cycle with confidence intervals across seeds.

Anyone, including the founder months later, can read the ledger and reconstruct exactly how the system grew, what it cost, and where it plateaued or regressed. Legibility is a feature, not documentation overhead.

## 3. The growth loop, step by step

One cycle, fully automatic once started:

1. ASSESS: evaluator scores current adapter on development probes per skill.
2. CHOOSE: curriculum controller picks target skill(s) and difficulty by expected gain.
3. STUDY: material engine produces a batch of problems; solver attempts them; verifier filters to correct traces.
4. TRAIN: LoRA update on verified traces plus replay slice plus gold anchor slice, inside budget.
5. TEST: evaluator scores candidate on held-out sets and retention sets.
6. DECIDE: accept if pre-registered criteria pass, else roll back.
7. RECORD: ledger entry written; efficiency eta_t computed; controller updates skill estimates.
8. REPEAT until budget for the day is spent, then sleep. Tomorrow it resumes from the ledger, not from a human's memory.

Founder intervention points are only: start/stop, budget changes, allowlist changes, phase promotion, and reading the ledger. That is the honest meaning of "without my intervention" at this scale.

## 4. Measuring exponential, honestly

- Capability C_t: weighted held-out score across skills, fixed weights pre-registered before main runs.
- Efficiency eta_t = (C_t - C_{t-1}) / R_t, where R_t is dollars, GPU-hours, and tokens, reported in all three units.
- Exponential claim requires: log(capability) or log(efficiency) growing roughly linearly over many cycles, sustained, with confidence intervals excluding flat, across at least two seeds, without retention collapse. Anything less gets reported as what it is: linear, sublinear, plateau, or regression.
- Known forces against exponential: diminishing returns as easy skills saturate, loss of plasticity in repeated LoRA cycles, data exhaustion in procedural generators, verifier coverage limits. The design expects these and measures where each one bites.
- Anti-faking rules: held-out sets are sealed, templates differ from study templates, difficulty ladder is fixed in advance, no cherry-picking cycles, rollbacks stay in the ledger and in the plots.

## 5. Phases and compute ladder

### Phase I, Ignition (now to Jan 15, 2027, MacBook, $370 max)
- Procedural skills only, no internet, single model, LoRA cycles, sealed evaluation, ledger.
- Conditions compared: C0 frozen base, C1 conventional periodic fine-tuning on fixed data, C2 PROMETHEUS loop with retention and rollback, C3 budget-matched fixed curriculum.
- Deliverable: paper plus public repo plus ledger plots. Success thresholds pre-registered: at least 20% efficiency gain over strongest baseline, retention at least 95%, positive unseen-task gains, 95% CI excluding zero, multi-seed reproducibility. Misses are publishable negative results.

### Phase II, Continuity (2027-2028, laptop plus small rented GPU)
- Longer runs, more skills, approved-corpus retrieval, first allowlisted internet reading with citations.
- Meta-learning question opens: does the controller get better at choosing what to study, measured as efficiency gain attributable to curriculum choices versus random choice ablation.
- Compute rule: rented GPU only after Phase I shows a real, replicated efficiency signal, and only inside a founder-set monthly cap. The system never rents compute itself; it may file a request in the ledger with evidence, the founder decides.

### Phase III, Generalization (2029-2031)
- Transfer across domains, tool use inside sandbox, code execution with tests, longer-horizon study plans the system writes and revises itself.
- External replication invited: other people run the loop on their hardware and compare ledgers.

### Later phases
- Scientific hypothesis generation with independent validation, embodied experimentation only through authorized human-run labs, and the long-horizon vision in the founding document. Each phase promotion requires demonstrated safety, retention, and honesty of measurement in the previous phase. No phase is owed; evidence decides.

## 6. Safety and integrity guardrails

- Sandbox: no network by default, filesystem limited to its workspace, resource caps enforced by the harness, not by the model's goodwill.
- Sealed evaluation and append-only ledger live outside the learner's writable area.
- Rollback always available; every adapter version kept with its ledger entry.
- No self-modification of code, verifiers, budgets, or constitution in Phase I-II. Later, any proposed change to its own study strategy is expressed as data and hyperparameters inside pre-set bounds, reviewed in the ledger, never as arbitrary code execution.
- Kill switch: founder can halt the loop at any time; halting loses nothing because state is the ledger plus versioned adapters.
- Honest reporting: negative results, plateaus, and rollbacks are first-class outputs. The system is rewarded by design only through measured held-out gains, so there is no incentive channel for appearing to grow.

## 7. What could make this fail, and what we learn then

| Failure | What it would mean | Design response |
|---|---|---|
| Verified traces too few at current skill | Model below the self-teaching threshold | Lower difficulty, add gold anchors, smaller skill steps |
| Gains on study templates, none held-out | Overfitting to generator quirks | Sealed templates, generalization set, report the gap |
| Retention collapses | Catastrophic forgetting dominates | Replay ratio up, lower LR, rollback rule catches it |
| Efficiency flat across cycles | No compounding; learning is linear at best | Publish; test whether controller ablation explains it |
| Model collapse from self-data | Error amplification | Verifier-only traces, gold anchor mix, diversity caps |
| Plateau from skill saturation | Curriculum exhausted | Add skills/difficulty ladder; measure saturation point |

## 8. Literature verification brief (for Claude Research)

Task: read this design plan and the founding document, then check the literature for prior work. Flag anything that has been done before, anything that anticipates the core claims, and anything that threatens novelty or feasibility. Do not be polite about overlaps; precise citations beat encouragement.

Questions to answer with citations:
1. Self-improvement loops where a model generates its own training data filtered by verifiers: STaR, ReST, Self-Instruct, Self-Rewarding, SPIN, and successors. What exactly did each show about sustained gains over many iterations, and where did gains saturate?
2. Recursive / open-ended self-improvement systems: AlphaZero-style self-play outside games, Voyager, ADAS, STOP, Gödel Agent, Darwin Gödel Machine, and any 2025-2026 systems that modify their own learning process. What was actually demonstrated versus claimed?
3. Continual learning under fixed budgets: catastrophic forgetting, loss of plasticity, replay, and measured learning-efficiency-over-time studies. Has anyone published a longitudinal eta_t curve like Section 4 under a hard dollar/compute cap on consumer hardware?
4. Model collapse from self-generated data: key results and the mitigations with evidence behind them.
5. Curriculum controllers that choose study targets by measured weakness / expected gain: prior art and measured benefit over fixed curricula.
6. Legible growth accounting: prior systems with append-only ledgers, rollback-on-regression acceptance rules, and sealed evaluation as the acceptance gate.
7. Novelty verdict: which parts of PROMETHEUS Phase I are (a) already done, (b) incremental combination, (c) genuinely open. Name the single strongest threat to the novelty claim and the single strongest feasibility threat.
8. Venue fit: given a Jan 15, 2027 preprint, which workshops or journals fit a budget-constrained longitudinal learning-efficiency study, with real deadlines.

Deliverable format: a table of prior systems with what they demonstrated, a novelty verdict per component, and a short list of design changes the literature forces on us before building.

## 9. Build order after literature check

1. Repo skeleton, ledger format, resource accountant. (Day 1)
2. Procedural generators plus verifiers for two skills, sealed held-out sets. (Days 2-3)
3. Solver, trace filter, LoRA training cycle on MLX-LM. (Days 4-6)
4. Evaluator, acceptance/rollback rule, controller v1. (Days 7-9)
5. Pilot cycles, calibrate difficulty and budget per cycle. (Days 10-12)
6. Pre-register thresholds, run main conditions C0-C3, multi-seed. (Following weeks)
7. Analysis, plots, manuscript, public repo and preprint by Jan 15, 2027.

Nothing in this plan requires the system to be conscious, agentic in the open world, or trusted. It requires it to be measurable. That is the flame we can actually light first.
