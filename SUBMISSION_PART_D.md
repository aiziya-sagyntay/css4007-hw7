## Part D — Simulated games

Commands:

```bash
python -m pip install -r requirements_part_d.txt
python part_d_blackjack.py --stage all
```

### Fixed-policy estimates

For seeds 11, 22 and 33, I collected 10000 games with hit below 20 and stick at
20-21. Model-based learning, every-visit Monte Carlo and TD read the same saved
histories in the same order. Values and visit counts were saved after 100,
1000 and 10000 games, separated by usable-ace flag. Model evaluation used
1e-6 tolerance and at most 10000 synchronous sweeps.

- [Saved logs and value/count tables](outputs/simulated-games/fixed/)
- [Model convergence](outputs/simulated-games/fixed/model_convergence.csv)
- [Frequent and rare states](outputs/simulated-games/fixed/frequent_rare_comparison.csv)

Unobserved pairs remain marked unobserved; no true rules fill missing data.
Estimates affected by unknown successors are labeled and left blank. Rare states
have less evidence, while TD with constant alpha also depends on recent outcomes.
The full report compares selected frequent and rare states at all checkpoints.

### Frozen-policy evaluation

| training_seed | policy | evaluation_seed | wins | losses | draws | cutoffs | mean_reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | baseline | 1011 | 2962 | 6462 | 576 | 0 | -0.35 |
| 11 | q_eps2 | 1011 | 4204 | 4894 | 902 | 0 | -0.069 |
| 11 | q_eps0 | 1011 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 22 | baseline | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | q_eps2 | 1022 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | q_eps0 | 1022 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 33 | baseline | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | q_eps2 | 1033 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | q_eps0 | 1033 | 4227 | 4877 | 896 | 0 | -0.065 |

Each Q table was trained from zero for 50000 games using alpha 0.1, gamma 1 and
epsilon 0.2 or 0. Exploratory actions were uniform and greedy ties were random
with a seeded action generator. Evaluation used fresh environments with paired
seeds 1011, 1022, 1033, 10000 games each, greedy actions, no exploration and no
updates. Actions can consume cards differently despite matching initial seeds.

q_eps2: improved over baseline in 3/3 seeds. q_eps0: improved over baseline in 3/3 seeds. 
Finite training does not guarantee improvement or an optimal policy.

- [Q-values, visit counts and policies](outputs/simulated-games/q_learning/)
- [All evaluation results](outputs/simulated-games/evaluation/summary.csv)
- [Changes from baseline](outputs/simulated-games/evaluation/improvement.csv)
- [Training curves](outputs/simulated-games/plots/training_rewards.png)
- [Frozen evaluation plot](outputs/simulated-games/plots/evaluation_rewards.png)
- [Full explanations and comparisons](outputs/simulated-games/report.md)

Model-based learning learns a model; Monte Carlo and TD learn state values.
These three methods evaluate a supplied policy. Q-learning learns action values
and chooses actions. Terminal updates have zero continuation. Usable aces can
change from 11 to 1, so separate values and policies are needed. Untried zeros
are initial estimates, not evidence that an action is good. Epsilon 0 removes
the exploration branch, but random tie-breaking can still vary actions.

A 100-player-action safety limit was enforced. Cut-offs are recorded separately,
excluded from win/loss/draw counts and never treated as full Monte Carlo returns.
See each stage's cutoffs.csv and the report for the count and handling.

Dependency versions from this run:
python 3.13.18, gymnasium 1.4.0, numpy 2.3.5, matplotlib 3.10.8.
