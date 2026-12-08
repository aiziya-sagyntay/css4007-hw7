# HW7 submission — Blackjack

**Student:** Sagyntay Aiziya  
**Course:** CSS-4007 Artificial Intelligence

## AI-use declaration

I used ChatGPT to help with calculations, Python code and explanations. I ran and checked the programs in Google Colab.

## Setup and reproduction

The completed notebook is [HW7_PartC_D.ipynb](HW7_PartC_D.ipynb).

- Python used in the notebook: 3.13.18.
- Part C uses only the Python standard library.
- Part D dependencies: Gymnasium 1.4.0, NumPy 2.3.5 and Matplotlib 3.10.8, listed in [requirements_part_d.txt](requirements_part_d.txt).
- Environment: `Blackjack-v1`, `natural=False`, `sab=False`.
- Discount: 1.0. TD/Q learning rate: 0.1. Tables start at zero.
- No API key or GPU is required.

From the repository root:

```bash
python part_c_replay.py
python -m pip install -r requirements_part_d.txt
MPLBACKEND=Agg python part_d_blackjack.py --stage all
```

Part D can also run in stages using `--stage fixed`, `--stage q` and `--stage evaluate`, in that order. The notebook creates an isolated environment without pip and installs packages using the main Python's `pip --python` option. `MPLBACKEND=Agg` avoids inheriting Colab's inline backend in that environment.

Exact run information is saved in [Part C run information](outputs/paper-replay/run_info.json) and [Part D run information](outputs/simulated-games/run_info.json).

## Part A — Count states and actions

The [paper folder](paper/) contains the written answers, formulas, legal-action examples and comparison table for Blackjack, Durak, tic-tac-toe and Nim. It also distinguishes full states, observations and hidden information.

The restricted Blackjack observation table has `10 × 10 × 2 = 200` entries and `200 × 2 = 400` Q entries. These exclude observations below 12 and the terminal marker. Durak hand counts describe only components of the full state; tic-tac-toe board encodings include illegal positions; Nim's pile-and-turn product is an encoding count.

## Part B — Paper calculations

Original calculations for model-based learning, every-visit Monte Carlo, TD(0) and Q-learning are in the paper folder, committed before the learning implementation. Original work should remain visible beside any later corrections.

The supplied policy hits below 20 and sticks at 20–21. END is terminal with zero continuation. The paper work uses two synchronous model sweeps, one Monte Carlo pass and two TD/Q passes without resetting between passes.

## Part C — Reproduce the calculations

The [replay program](part_c_replay.py) reads the exact supplied [game histories](data/paper-games.csv) and [state definitions](data/states.csv). It does not simulate replacement games.

- [Full printed replay](outputs/paper-replay/replay.txt)
- [Numeric paper reference](paper_reference.csv)
- [All paper-versus-program comparisons](outputs/paper-replay/paper_comparison.csv)
- [Detailed results and explanations](outputs/paper-replay/explanation.md)

All 247 numeric comparisons matched within tolerance `1e-12`. The maximum absolute difference was approximately `2.78e-17`, caused by floating-point representation. Calculations retain full precision internally.

| Method | State / action | Sweep / pass | Paper result | Program result, rounded | Difference |
| --- | --- | --- | --- | --- | --- |
| Model-based | A | Sweep 2 | -1/3 | -0.3333333333333333 | 0 at stored float precision |
| Monte Carlo | A | Pass 1 | -1/3 | -0.3333333333333333 | 0 at stored float precision |
| TD(0) | A | Pass 2 | -0.14003 | -0.14003 | Less than 1e-12 |
| Q-learning | A / hit | Pass 2 | -0.13922 | -0.13922 | 0 |

The full CSV identifies each method, state/action, sweep/pass/update, metric, paper result, program result and actual difference. Unobserved model pairs are marked explicitly. At B/stick, the rewards +1 and -1 give mean reward zero.

The methods need not agree after limited experience: model-based learning uses a learned model, Monte Carlo averages full returns, TD uses current successor-state values, and Q-learning maximizes over both successor actions. An untried action's zero is only initialization. Replay checks updates, not exploration or action selection.

## Part D — Simulated games

### Fixed-policy value estimates

For each seed 11, 22 and 33, I collected 10,000 games using hit-below-20. Only the first reset was seeded. The three estimators then read the same saved games in the same order. Logs record observations, actions, rewards, successors and terminal flags. Terminal successors are converted to END for learning.

Values and counts were saved after 100, 1,000 and 10,000 games. Model evaluation used tolerance `1e-6` and at most 10,000 synchronous sweeps. All nine checkpoints converged, requiring 5–12 sweeps.

- [Fixed-policy logs and estimates](outputs/simulated-games/fixed/)
- [Model convergence](outputs/simulated-games/fixed/model_convergence.csv)
- [Values without a usable ace](outputs/simulated-games/fixed/grids_no_usable_ace.md)
- [Values with a usable ace](outputs/simulated-games/fixed/grids_usable_ace.md)
- [Frequent and rare state comparisons](outputs/simulated-games/fixed/frequent_rare_comparison.csv)

Unobserved states and pairs remain marked; initialized zeros are not presented as observed estimates. Model values affected by missing successor information would be blank and flagged. None were affected in this run. The grid includes sums below 12 and may contain unreachable observation combinations, which remain unobserved.

For seed 11, state `(20,10,0)` had 6, 60 and 606 visits across the checkpoints. Its Monte Carlo estimate changed from 0.3333 to 0.4667 to 0.4158. State `(4,6,0)` had 0, 1 and 1 visits; its Monte Carlo estimate was missing, then -1 and -1. One outcome gives weak evidence. Model estimates can still change as successor estimates improve; constant-rate TD remains sensitive to recent outcomes. The full report covers selected frequent and rare states for all seeds. No exact value reference is supplied.

### Q-learning and baseline evaluation

Six fresh Q tables were trained: 50,000 games for each seed and epsilon 0.2 or 0. Exploration chooses uniformly between both actions. Greedy ties use a seeded action generator. Epsilon 0 removes the exploration branch but retains random tie-breaking.

Each frozen table and the baseline were evaluated for 10,000 new games with paired seeds 1011, 1022 and 1033. Each policy restarted the environment with the same evaluation seed. Different actions may consume cards differently. Evaluation used greedy actions, no exploration and no updates; assertions checked that frozen tables were unchanged.

| Training seed | Policy / training epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | Baseline | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q / 0.2 | 1011 | 4204 | 4894 | 902 | 0 | -0.0690 |
| 11 | Q / 0 | 1011 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 22 | Baseline | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q / 0.2 | 1022 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | Q / 0 | 1022 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 33 | Baseline | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q / 0.2 | 1033 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | Q / 0 | 1033 | 4227 | 4877 | 896 | 0 | -0.0650 |

### Plots and learned policies

- [Q-values, state-action counts and frozen tables](outputs/simulated-games/q_learning/)
- [Policies without a usable ace](outputs/simulated-games/q_learning/policies_no_usable_ace.md)
- [Policies with a usable ace](outputs/simulated-games/q_learning/policies_usable_ace.md)
- [Training mean reward in blocks of 1,000 games](outputs/simulated-games/plots/training_rewards.png)
- [Frozen-policy evaluation plot](outputs/simulated-games/plots/evaluation_rewards.png)
- [Evaluation summaries](outputs/simulated-games/evaluation/summary.csv)
- [Full report](outputs/simulated-games/report.md)

### Explain the results

Both Q-learning settings improved on the baseline in all three seeds. Across seeds, mean evaluation reward was -0.3531 for the baseline, -0.0697 for epsilon 0.2 and -0.0732 for epsilon 0. Epsilon 0.2 performed better in two seeds, while epsilon 0 performed better in seed 33. These finite results do not establish an optimal policy or guarantee future improvement. Training rewards include exploration and are separated from frozen evaluation rewards.

Model-based learning learns transition probabilities and rewards. Monte Carlo and TD learn state values. These three methods evaluate a supplied policy, while Q-learning learns action values and chooses actions. Terminal TD/Q targets contain only the observed reward. A usable ace can change from 11 to 1, affecting the outcome of a hit, so ace flags need separate values and policies. Untried Q entries remain labeled initialized estimates; limited visits can produce poor choices.

A 100-player-action limit was enforced. No cut-offs occurred in collection, training or evaluation. Any incomplete fixed-policy games would be excluded for all three estimators and would not count as full Monte Carlo returns. Cut-offs are recorded separately from wins, losses and draws. Q-learning retains earlier valid updates but skips a final artificial cut-off transition. Completed games determine reported mean rewards.
