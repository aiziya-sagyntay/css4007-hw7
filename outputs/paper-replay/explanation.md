# Part C results

The program reads the supplied CSV histories: four games, eight transitions.
It uses gamma = 1, alpha = 0.1, zero initialization, two synchronous
model-based sweeps, one every-visit Monte Carlo pass and two TD/Q passes.

Comparison: 247 numeric checks, 0 mismatches at tolerance 1e-12.
Maximum absolute difference: 2.7755575615628914e-17. Small differences within
tolerance are floating-point representation effects; saved values are not rounded.
The reference was transcribed independently from the Part B solution in the chat.
This is not a verification of the handwritten photographs. Check those pages
against paper_reference.csv before submitting. If your original has a different
number, keep it visible, record it in the reference and add a separate correction.
Do not silently replace the original calculation.

Model-based V2 and Monte Carlo agree here: A = -1/3, B-E = 0.
TD after two passes: A = -0.14003, B = -0.0181, C-E = 0.
Q after two passes: Q(A,hit) = -0.13922, Q(B,stick) = -0.0181;
all other entries remain zero. Greedy actions: A stick, B hit, C-E ties.
At B, untried hit remains zero. Its zero is initialization, not evidence of a
good action. Unlike TD, Q-learning maximizes over both successor actions.

Unobserved model pairs are explicitly marked in model_coverage.csv. No
transition model is invented for them. Every fixed-policy pair needed in this
small replay was observed, so no required successor estimate is missing.
B/stick has two rewards (+1 and -1), giving mean reward zero.

The methods use different estimators and processing amounts. The learned
model and Monte Carlo averages use the four samples; TD and Q use incremental
updates and replay twice. Model-based/MC/TD evaluate the supplied policy;
Q-learning estimates action values using a maximizing target. The small,
constructed sample does not establish true probabilities or an optimal policy.
END always has zero continuation. Replay checks arithmetic only and does not
test action selection or exploration. No new games are simulated in Part C.

## Reproduce

From the repository root: `python part_c_replay.py`

Outputs: `outputs/paper-replay/`. Dependency: Python standard library only.
The Python version and input SHA-256 hashes are in run_info.json.
