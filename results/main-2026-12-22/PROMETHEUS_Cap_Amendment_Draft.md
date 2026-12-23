# PROMETHEUS cap amendment, draft for the pre-registration

Status: drafted Dec 23, 2026, 12:07am CST, for Bidit's review. Not committed. Append to docs/PRE_REGISTRATION.md as a dated amendment, original text unchanged, before any analysis of the main run.

## Amendment 2, December 22, 2026: total budget cap raised from $35 to about $42

The pre-registration set a $35 total hard cap, costed from the pilot ledger and the 8-cycle smoke projection, with a $5 per-pod guard for the main run.

On December 22, 2026, main seed 0 was launched alone under that guard, with seeds 1 to 4 conditional on the first C2 cycle projecting under $5 per pod. C2 cycle 1 completed and was accepted in 26.2 minutes. The runner then projected $6.74 per pod for all 16 cycles, above the $5 guard, and stopped cleanly with state saved and the partial archive extracted and checksum-verified. Seeds 1 to 4 did not launch.

The measured cycle cost, not any result, is what exceeded the projection. At the point of the decision, the only main-run outcome seen was seed 0 C2 cycle 1 exam scores (algebra 0.873, code 0.71, against base 0.737 and 0.517). No other seed, condition, or cycle had run, and no C2 versus C4 comparison existed.

Decision, December 22, 2026, about 11:46pm CST: raise the total cap from $35 to about $42 and the per-pod guard from $5 to $7, and run all five seeds. The alternatives were cutting seeds or cycles, which would have weakened the pre-registered design, or stopping after one partial seed. Design integrity was chosen over the original cap, and the raise is recorded here rather than absorbed silently.

Accounting at the decision: prior billed spend about $6.14 (pilot, smoke, and the two stopped seed 0 launches). Projected main run about $33.70 at $6.74 per pod across five pods, for a projected total of about $40 to $41 including setup overhead, inside the raised cap. Seed 0 restarted fresh alongside seeds 1 to 4 rather than resuming from cycle 1, because there was no clean route to upload the partial archive back to a pod; same seed and design, cycle 1 repeated, about $0.65 extra, counted in the total.

What did not change: model, conditions C0/C2/C4, seeds 0 to 4, 8 cycles, problem sets, gate rule, curriculum, pool cap, measures, and thresholds. The dollar frontier in the paper reports actual billed cost including setup, failures, and the repeated cycle, not runner-logged time alone.

Addendum, December 23, 2026, recorded before analysis: seed 1 ran slower than the other pods and stopped after C2 cycle 1 with a projection of $7.07 against its $7.00 guard, state saved and archive verified on the pod. At about 1:35am CST its guard alone was raised to $7.50 and it resumed in place on the same pod, so no completed work was lost or repaid; worst-case total at that point was about $41.50. By then, C2 exam scores through cycle 3 or 4 had been seen for seeds 0, 2, 3, and 4; no C4 cycle had completed, no C2 versus C4 comparison existed, and no analysis had been run. The reason for the raise was measured pod speed, not any result.

Closing accounting, December 23, 2026: all five seeds finished C2 and C4, 8 cycles each, ARCHIVE_OK, full archives with weights extracted and sha256-verified, all pods terminated, zero charging. Runner-logged main spend was $30.46 (seed 0 $5.70, seed 1 $6.67, seed 2 $6.24, seed 3 $6.25, seed 4 $5.60), about $36.60 including the prior $6.14. Billed by pod age at $0.89 per hour, including idle and extraction time, the project total is estimated at about $42.1 to $42.3, slightly over the about-$42 cap; the exact billed total from the RunPod console replaces this estimate in the paper's dollar frontier. RunPod's low-balance notice at 7:24am CST showed $4.73 remaining, so no further loading was needed.

## Paste-ready instruction for Claude Code

Append the amendment above, including the December 23 addendum and closing accounting, to docs/PRE_REGISTRATION.md as Amendment 2. Do not edit the original pre-registration text or Amendment 1. Commit with a message naming the cap raise, the measured $6.74 per pod projection, and the seed 1 guard raise to $7.50. Report the commit hash. Do not change any config, threshold, or analysis code, and do not start analysis until this commit is in.
