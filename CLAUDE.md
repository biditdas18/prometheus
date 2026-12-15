# Instructions for Claude Research

Read `docs/DESIGN_PLAN.md` and `docs/FOUNDING_DOCUMENT.md` in full before answering.

Your first task is the literature verification brief in Section 8 of the design plan:

1. Check prior work on verifier-filtered self-improvement loops (STaR, ReST, Self-Instruct, Self-Rewarding, SPIN, successors): what was demonstrated over many iterations, and where did gains saturate?
2. Check recursive and open-ended self-improvement systems (AlphaZero-style self-play outside games, Voyager, ADAS, STOP, Gödel Agent, Darwin Gödel Machine, 2025-2026 successors): demonstrated versus claimed.
3. Check continual learning under fixed budgets, catastrophic forgetting, loss of plasticity, and any published longitudinal learning-efficiency curve under a hard dollar or compute cap on consumer hardware.
4. Check model collapse from self-generated data and mitigations with evidence.
5. Check curriculum controllers that choose study targets by measured weakness or expected gain.
6. Check legible growth accounting: append-only ledgers, rollback-on-regression acceptance, sealed evaluation as the acceptance gate.
7. Give a novelty verdict per component: already done, incremental combination, or genuinely open. Name the single strongest threat to novelty and the single strongest feasibility threat. Cite precisely. Do not be polite about overlaps.
8. Suggest venue fit for a January 15, 2027 preprint, with real deadlines.

Deliverable: a table of prior systems with what they demonstrated, the novelty verdict, and design changes the literature forces before building. Write it to `docs/LITERATURE_REVIEW.md`.

Rules: honest measurement, no inflated claims, exponential growth is a hypothesis to test and never a target to fake, negative results are legitimate.
