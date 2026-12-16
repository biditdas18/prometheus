# Progress log

Newest first. Numbers come from the ledgers under `runs/`; if this file and a ledger disagree, the ledger is right.

## 2026-12-16

**Failure and fix**
- The first smoke run on a rented RTX 4090 ran out of GPU memory at the first training step. Sampling and the base evaluation had finished. The pilot did not run. Cost: $0.05, as reported from that ledger.
- Cause: the trainer kept every layer's activations and built full-vocabulary scores for whole batches. Fixed with gradient checkpointing and a loss that scores only completion tokens, 512 at a time. Batch size, learning rate, verifiers, evaluation splits and acceptance rules are unchanged.
- Checked on the MacBook's GPU with the PyTorch path: the same batch fell from 17.1 GB to 5.9 GB, with loss and gradient norm matching to within 0.003. A worst-case batch (4 sequences of about 1,570 tokens) took 8.0 GB for the 1.5B and 12.9 GB for the 3B. Not yet confirmed on an NVIDIA card.
- Every GPU run now trains on one worst-case batch per model before anything else, so a memory problem shows up in the first minutes.

**MacBook pilot, Qwen2.5-1.5B-Instruct, seed 0: incomplete.** It stopped during cycle 1 sampling after about one hour when its session ended, and has been restarted from the last finished step. Finished so far:

| Skill and level | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Algebra, pass@1 / pass@8 | 0.91 / 1.00 | 0.85 / 1.00 | 0.60 / 1.00 | 0.55 / 0.94 |
| Code, pass@1 / pass@8 | 0.70 / 0.98 | 0.60 / 0.84 | 0.38 / 0.62 | 0.20 / 0.54 |

These are 100 development problems per cell with 8 samples each. They show room to improve, not improvement. Base scores on unseen template families, greedy, 300 problems per skill: algebra 0.71, code 0.33.

**Spend to date:** $0.05 external GPU.

## 2026-12-15

**Done**
- Plan approved, including: the PROMETHEUS loop also runs on the external GPU, one reference price for all compute, three seeds before a second model, a pooled kill test, verified traces kept after a rollback, and the 20% threshold judged on cumulative efficiency at equal spend.
- Built the pilot runner: algebra and code generators, deterministic verifiers, sandbox, MLX and PyTorch LoRA backends, hash-chained ledger, dollar and time caps, resume.
- Started the Qwen2.5-1.5B-Instruct pilot on the MacBook, seed 0.

**Decisions and reasons**
- Algebra scoring ignores output format. In the first smoke test many "wrong" answers were right but lacked `\boxed{}`, so strict scoring would have counted learning the format as a gain. Format compliance is recorded separately.
- Held-out code families got easier operations mixed in. On 16 problems the 1.5B base scored 1 of 16 on them, too close to the floor to show a change.
- Pilot training uses only the model's own verified traces, with no gold anchors or replay, so a gain can be credited to self-improvement.
- MLX AdamW now applies bias correction, as PyTorch does. Without it the MacBook's adapter norm was about four times the PyTorch one on identical data.
- Final-test template families exist in code but have not been sampled for any model.

**Results:** none yet. Smoke-run scores are too small to mean anything.

**Spend:** $0 external GPU.

**Not checked:** the PyTorch path on an NVIDIA GPU; the sandbox on x86 Linux; float16 training on Kaggle T4 cards. Energy figures use assumed wattages.
