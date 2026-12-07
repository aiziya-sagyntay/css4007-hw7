## Part C — Reproduce the calculations

Command: `python part_c_replay.py`

The code reads the exact supplied histories. It uses gamma 1, alpha 0.1,
zero initialization, two synchronous model-based sweeps, one every-visit
Monte Carlo pass and two TD/Q-learning passes.

- [Full replay output](outputs/paper-replay/replay.txt)
- [Paper-versus-program comparison](outputs/paper-replay/paper_comparison.csv)
- [Independent numeric paper reference](paper_reference.csv)
- [Results and discrepancies](outputs/paper-replay/explanation.md)
- [Parameters and Python version](outputs/paper-replay/run_info.json)

The comparison checks model counts/probabilities/rewards, both sweeps,
Monte Carlo returns/counts/averages, every TD/Q update and pass-final tables.
Values are compared at tolerance 1e-12 without rounding during learning.
The reference was transcribed from the Part B solution in the chat; the
handwritten originals must also be checked before submission. Any corrections
must be documented alongside the unchanged originals.

| Method | State / action | Sweep / pass | Paper result | Program result | Difference |
| --- | --- | --- | --- | --- | --- |
| Model-based | A | Sweep 2 | -1/3 | -1/3 | 0 |
| Monte Carlo | A | Pass 1 | -1/3 | -1/3 | 0 |
| TD(0) | A | Pass 2 | -0.14003 | -0.14003 | < 1e-12 |
| Q-learning | A / hit | Pass 2 | -0.13922 | -0.13922 | < 1e-12 |

The full CSV includes every numeric comparison and its actual difference.
Different update rules and processing amounts explain differences across
methods. Untried actions have initialized zeros, not evidence of good play.
Replay verifies updates; action selection and exploration are tested in Part D.
