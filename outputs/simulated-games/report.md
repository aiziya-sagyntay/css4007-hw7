# HW7 Part D results

The environment is Blackjack-v1 with natural=False and sab=False. Only observations, rewards and public transition results are used.
Discount = 1, TD/Q learning rate = 0.1. The first reset is seeded; later resets continue the same environment sequence.

## Frozen-policy evaluation

| training_seed | evaluation_seed | policy | wins | losses | draws | cutoffs | mean_reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 1011 | baseline | 2962 | 6462 | 576 | 0 | -0.35 |
| 11 | 1011 | q_eps2 | 4204 | 4894 | 902 | 0 | -0.069 |
| 11 | 1011 | q_eps0 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 22 | 1022 | baseline | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | 1022 | q_eps2 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | 1022 | q_eps0 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 33 | 1033 | baseline | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | 1033 | q_eps2 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | 1033 | q_eps0 | 4227 | 4877 | 896 | 0 | -0.065 |

Each policy starts a fresh evaluation environment with the same paired seed. Different actions consume cards differently; these are not identical card-by-card games. Evaluation has no learning or exploratory branch. Greedy ties use a seeded random generator.

## Improvement over baseline

| training_seed | policy | baseline_mean | q_mean | improvement | improved |
| --- | --- | --- | --- | --- | --- |
| 11 | q_eps2 | -0.35 | -0.069 | 0.28099999999999997 | True |
| 11 | q_eps0 | -0.35 | -0.0798 | 0.2702 | True |
| 22 | q_eps2 | -0.3546 | -0.0638 | 0.29080000000000006 | True |
| 22 | q_eps0 | -0.3546 | -0.0748 | 0.27980000000000005 | True |
| 33 | q_eps2 | -0.3546 | -0.0763 | 0.2783 | True |
| 33 | q_eps0 | -0.3546 | -0.065 | 0.2896 | True |

q_eps2: improved in 3 of 3 seeds; mean evaluation reward = -0.0697, mean change from baseline = +0.2834.
q_eps0: improved in 3 of 3 seeds; mean evaluation reward = -0.0732, mean change from baseline = +0.2799.

These finite experiments do not guarantee improvement or establish an optimal strategy. All seeds and both epsilon settings are reported. Training rewards include exploration and are plotted separately from frozen evaluation.

## Model convergence and missing data

Nonconverged model checkpoints: 0 of 9. Tolerance = 1e-6; maximum = 10000 synchronous sweeps.
All three fixed-policy estimators read the same saved games in the same order. Checkpoints occur after 100, 1000 and 10000 attempted games. Unobserved states/pairs remain marked unobserved. The model is built only from observed transitions; no true probabilities or hidden game rules fill gaps.
A zero placeholder may be used during model iteration for an unknown successor. Its effect is propagated backward through observed edges. Affected model values are blank and labeled missing_successor. Complete sampled episodes normally provide each required successor transition, so this issue need not occur in this run.

## Frequently and rarely visited states

### Seed 11: frequent

| checkpoint | player_sum | dealer_card | usable_ace | visits | model_value | mc_value | td_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 20 | 10 | 0 | 6 | 0.3333333333333333 | 0.3333333333333333 | 0.1729 |
| 1000 | 20 | 10 | 0 | 60 | 0.4666666666666667 | 0.4666666666666667 | 0.5111009581111883 |
| 10000 | 20 | 10 | 0 | 606 | 0.4158415841584158 | 0.4158415841584158 | 0.43929552797343135 |
| 100 | 19 | 10 | 0 | 7 | -0.2952380952380952 | -0.2857142857142857 | -0.279459 |
| 1000 | 19 | 10 | 0 | 61 | -0.6649852879361076 | -0.6885245901639344 | -0.7754312076014195 |
| 10000 | 19 | 10 | 0 | 447 | -0.7285333452213626 | -0.7360178970917226 | -0.7230876053132103 |
| 100 | 18 | 10 | 0 | 6 | -0.17777777777777778 | 0.0 | -0.161459 |
| 1000 | 18 | 10 | 0 | 43 | -0.647229146504785 | -0.5813953488372093 | -0.8186907364798415 |
| 10000 | 18 | 10 | 0 | 415 | -0.7588582398070697 | -0.7373493975903614 | -0.9427100298893586 |

### Seed 11: rare

| checkpoint | player_sum | dealer_card | usable_ace | visits | model_value | mc_value | td_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 4 | 6 | 0 | 0 |  |  |  |
| 1000 | 4 | 6 | 0 | 1 | -0.619925972465035 | -1.0 | 0.0 |
| 10000 | 4 | 6 | 0 | 1 | -0.6928299931129962 | -1.0 | 0.0 |
| 100 | 4 | 9 | 0 | 0 |  |  |  |
| 1000 | 4 | 9 | 0 | 1 | -0.6529983305274971 | 1.0 | 0.0 |
| 10000 | 4 | 9 | 0 | 1 | -0.48834399111265575 | 1.0 | 0.0 |
| 100 | 12 | 4 | 1 | 0 |  |  |  |
| 1000 | 12 | 4 | 1 | 0 |  |  |  |
| 10000 | 12 | 4 | 1 | 1 | -0.6659898680682773 | -1.0 | -0.07446210444577427 |

### Seed 22: frequent

| checkpoint | player_sum | dealer_card | usable_ace | visits | model_value | mc_value | td_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 20 | 10 | 0 | 4 | 0.5 | 0.5 | 0.1729 |
| 1000 | 20 | 10 | 0 | 65 | 0.4 | 0.4 | 0.2852321207521159 |
| 10000 | 20 | 10 | 0 | 633 | 0.41706161137440756 | 0.41706161137440756 | 0.09364138399223257 |
| 100 | 18 | 10 | 0 | 4 | -1.0 | -1.0 | -0.34390000000000004 |
| 1000 | 18 | 10 | 0 | 43 | -0.76926720238412 | -0.7906976744186046 | -0.8362019607772198 |
| 10000 | 18 | 10 | 0 | 444 | -0.7192519342088599 | -0.7162162162162162 | -0.7817411732685576 |
| 100 | 19 | 10 | 0 | 2 | -0.25 | -0.5 | -0.081 |
| 1000 | 19 | 10 | 0 | 46 | -0.825858123569794 | -0.8043478260869565 | -0.9286027379478339 |
| 10000 | 19 | 10 | 0 | 441 | -0.7742293141634771 | -0.780045351473923 | -0.8322545800462924 |

### Seed 22: rare

| checkpoint | player_sum | dealer_card | usable_ace | visits | model_value | mc_value | td_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 4 | 2 | 0 | 0 |  |  |  |
| 1000 | 4 | 2 | 0 | 0 |  |  |  |
| 10000 | 4 | 2 | 0 | 2 | -0.5218107882111992 | -1.0 | -0.08158422954467229 |
| 100 | 4 | 7 | 0 | 0 |  |  |  |
| 1000 | 4 | 7 | 0 | 0 |  |  |  |
| 10000 | 4 | 7 | 0 | 2 | -0.6173414504858974 | 0.0 | -0.09794537525331251 |
| 100 | 12 | 3 | 1 | 1 | 0.0 | 0.0 | 0.0 |
| 1000 | 12 | 3 | 1 | 1 | 0.8 | 0.0 | 0.0 |
| 10000 | 12 | 3 | 1 | 2 | 0.17991229891339167 | -0.5 | -0.02579394519734839 |

### Seed 33: frequent

| checkpoint | player_sum | dealer_card | usable_ace | visits | model_value | mc_value | td_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 20 | 10 | 0 | 5 | 0.8 | 0.8 | 0.32851 |
| 1000 | 20 | 10 | 0 | 70 | 0.37142857142857144 | 0.37142857142857144 | 0.518775483751841 |
| 10000 | 20 | 10 | 0 | 616 | 0.45454545454545453 | 0.45454545454545453 | 0.4925601112242385 |
| 100 | 19 | 10 | 0 | 4 | -0.55 | -0.5 | -0.2268 |
| 1000 | 19 | 10 | 0 | 49 | -0.6762258150013252 | -0.6530612244897959 | -0.6877451860851964 |
| 10000 | 19 | 10 | 0 | 496 | -0.7477616699473748 | -0.7379032258064516 | -0.7857580591009701 |
| 100 | 16 | 10 | 0 | 5 | -0.64 | -0.6 | -0.34390000000000004 |
| 1000 | 16 | 10 | 0 | 37 | -0.6836049885029477 | -0.7297297297297297 | -0.6228108230948723 |
| 10000 | 16 | 10 | 0 | 447 | -0.7453568324946162 | -0.7427293064876958 | -0.43412770204152507 |

### Seed 33: rare

| checkpoint | player_sum | dealer_card | usable_ace | visits | model_value | mc_value | td_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 5 | 3 | 0 | 0 |  |  |  |
| 1000 | 5 | 3 | 0 | 0 |  |  |  |
| 10000 | 5 | 3 | 0 | 2 | -0.6725118287457366 | -1.0 | -0.11936468021293259 |
| 100 | 4 | 4 | 0 | 0 |  |  |  |
| 1000 | 4 | 4 | 0 | 1 | -0.4952133961366916 | -1.0 | -0.0017509655800000007 |
| 10000 | 4 | 4 | 0 | 3 | -0.354502945205124 | -1.0 | -0.07812870419149232 |
| 100 | 4 | 6 | 0 | 0 |  |  |  |
| 1000 | 4 | 6 | 0 | 1 | -0.6334518398268398 | -1.0 | -0.000791 |
| 10000 | 4 | 6 | 0 | 3 | -0.4607999779229434 | -0.3333333333333333 | -0.0887971042900562 |

The selected states are chosen by their visit counts after 10000 games. Earlier rows show how each estimate changes with more data. Rare states can have only a few outcomes and extreme estimates; an estimate may first appear after a later checkpoint. Frequent states have more evidence, but TD with constant alpha remains sensitive to recent outcomes. There is no supplied exact value reference, and the methods need not agree.

## Interpretation

Model-based learning estimates transition probabilities and mean rewards, then evaluates the fixed policy. Monte Carlo averages every-visit full returns. TD updates state values after each observed transition. These three methods predict the value of the supplied hit-below-20 policy. Q-learning estimates action values and chooses actions; its update uses the maximum over both next-state actions.
For a terminal transition, continuation is zero: the TD/Q target is the observed reward. Usable aces change the effect of a hit because an ace counted as 11 can become 1. Therefore values and policies are separated by the usable-ace flag.
Epsilon 0.2 explores uniformly over stick and hit. Epsilon 0 has no exploration branch but can still choose different actions when greedy values tie. Untried Q entries remain initialized zeros and are labeled initialized_untried, not learned evidence. Limited coverage can produce poor greedy choices.

## Safety limit and exclusions

Total recorded cut-offs across fixed collection, Q training and evaluation: 0.
Every game has a 100-player-action limit. Cut-offs are recorded separately and never counted as wins, losses or draws. Entire incomplete fixed-policy games are excluded for all three estimators, especially Monte Carlo; mean rewards use completed games. Q-learning retains earlier valid updates but skips the final artificial cut-off transition. Cut-off CSVs give game IDs and reasons; an empty CSV means none occurred.

## Files and commands

`python part_d_blackjack.py --stage all` runs collection, estimation, training, frozen evaluation and reports.
Stages can also be run separately with --stage fixed, --stage q, or --stage evaluate. The evaluate stage also regenerates plots and this report. Versions and parameters are saved in run_info.json.

Fixed-policy observations and counts include sums below 12; grids cover sums 4-21. This is an encoding grid, not a claim that every ace/sum combination is reachable. Blank entries are unobserved. Grid cells show value / count. Full-precision CSVs accompany rounded display grids.

## Source

[Gymnasium Blackjack documentation](https://gymnasium.farama.org/environments/toy_text/blackjack/).
