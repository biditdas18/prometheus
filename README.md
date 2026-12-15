# Project PROMETHEUS

The flame of intelligence.

PROMETHEUS investigates whether an AI system can demonstrate sustained, independently verifiable improvements in learning efficiency across successive learning cycles under a fixed computational budget.

Phase I: a bounded self-improving learning loop on consumer hardware. A small open-weight model chooses what to practice, generates problems, keeps only verifier-confirmed traces, trains with LoRA, faces sealed held-out evaluation, accepts or rolls back each update, and records every cycle in an append-only growth ledger.

Learning efficiency: eta_t = capability gained / resources consumed.

Exponential growth is the hypothesis under test, never a target to fake. Negative results are publishable results.

- Design plan: `docs/DESIGN_PLAN.md`
- Founding document: `docs/FOUNDING_DOCUMENT.md`
- Literature verification brief: Section 8 of the design plan

Founder: Bidit Das. Phase I deadline: January 15, 2027.
