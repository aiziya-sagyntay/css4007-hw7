# HW7 Part D — Simulated Blackjack

Run the notebook cells in order in Google Colab. The notebook creates a separate
Python environment with pinned dependencies so it does not replace Colab's
preinstalled packages. No GPU or API key is required.

## Terminal commands

```bash
python -m pip install -r requirements_part_d.txt
python part_d_blackjack.py --stage all
```

Separate stages:

```bash
python part_d_blackjack.py --stage fixed
python part_d_blackjack.py --stage q
python part_d_blackjack.py --stage evaluate
```

The fixed stage generates and saves 10000 games for each seed 11, 22, 33.
Model-based learning, every-visit Monte Carlo and TD then read the same saved
games. Checkpoints are 100, 1000, 10000 games. There are separate value/count
tables and display grids for each usable-ace flag. Model evaluation uses only
sampled transitions, tolerance 1e-6 and at most 10000 synchronous sweeps.

Q training uses 50000 games for each seed and epsilon 0.2 / 0, independent
fresh zero tables, alpha 0.1, gamma 1, uniform exploratory actions and seeded
random greedy ties. All fixed-policy observations, including sums below 12,
are supported. Unvisited observation combinations and untried actions are
explicitly marked; their initialized zeros are not reported as observed values.

The evaluation stage freezes the six saved Q tables and evaluates them and
the baseline on 10000 games per policy with seeds 1011, 1022, 1033. The baseline
is evaluated once per seed and shared between the two comparisons. Each policy
gets a fresh environment with the same evaluation seed. No updates or exploration
occur during evaluation. Different actions can consume random cards differently.

Outputs: outputs/simulated-games/. Run information records versions and parameters.
The report explains the results, rare/frequent states, missing data, exploration,
terminal transitions, aces and cut-offs. Plots separate training from evaluation.
Grid displays are rounded for readability; underlying CSVs retain full precision.
Gzipped CSV logs can be read with Python gzip, pandas.read_csv or decompressed.

## Safety limit

At most 100 player actions are allowed per game. Incomplete fixed games are
excluded from all three estimators. They are not complete Monte Carlo returns.
Q-learning retains preceding valid updates and skips the final cut-off transition.
Cut-offs are excluded from win/loss/draw counts and reward means. Their game IDs
and reasons are saved in the three cutoffs.csv files; empty files mean no cut-offs.

## Upload to your fork

Run the notebook; the last cell downloads only Part D files and its own outputs.
Extract the ZIP and upload its contents to the repository root. Also upload the
executed notebook. Preserve the existing paper folder and Part C files.
Use SUBMISSION_PART_D.md when completing the Part D section of SUBMISSION.md.
The rest of SUBMISSION.md still needs links to your actual paper work, Part C
and the AI-use declaration required by the assignment.

Environment reference: https://gymnasium.farama.org/environments/toy_text/blackjack/
