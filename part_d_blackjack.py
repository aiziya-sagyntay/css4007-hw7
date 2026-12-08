"""HW7 Part D: python part_d_blackjack.py --stage all"""
import argparse
import csv
import gzip
import hashlib
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = (11, 22, 33)
CHECKPOINTS = (100, 1000, 10000)
ALPHA, GAMMA, LIMIT, MODEL_TOL, MAX_SWEEPS = .1, 1., 100, 1e-6, 10000
STATES = [(p, d, a) for p in range(4, 22) for d in range(1, 11) for a in (0, 1)]
END = "END"
LOG_FIELDS = ["seed", "game", "step", "observation", "action", "reward",
              "next_observation", "next_state", "terminated", "truncated", "cutoff"]


def env_new():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_tuple(obs):
    return tuple(int(x) for x in obs)


def baseline(obs):
    return int(obs[0] < 20)


def greedy(q, state, rng):
    values = q.get(state, (0., 0.))
    best = max(values)
    candidates = [a for a in (0, 1) if values[a] == best]
    return int(rng.choice(candidates))


def play(env, observation, choose, update=None):
    """Uses observations only. No hidden cards or environment internals."""
    trace = []
    state = obs_tuple(observation)
    for step in range(1, LIMIT + 1):
        action = int(choose(state))
        observed_next, reward, terminated, truncated, _ = env.step(action)
        observed_next = obs_tuple(observed_next)
        cutoff = bool(not terminated and (truncated or step == LIMIT))
        nxt = END if terminated else observed_next
        t = dict(step=step, observation=state, action=action, reward=float(reward),
                 next_observation=observed_next, next_state=nxt,
                 terminated=bool(terminated), truncated=bool(truncated), cutoff=cutoff)
        trace.append(t)
        if update is not None:
            update(t)
        if terminated or cutoff:
            return trace, bool(terminated)
        state = observed_next
    raise AssertionError("Safety limit was not enforced")


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fields is None:
            raise ValueError("Empty output needs field names")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_trace(writer, trace, seed, game):
    for t in trace:
        row = dict(seed=seed, game=game, **t)
        for key in ("observation", "next_observation", "next_state"):
            if row[key] != END:
                row[key] = json.dumps(row[key], separators=(",", ":"))
        writer.writerow(row)


def model_evaluate(counts, reward_sums, visits):
    """Synchronous fixed-policy evaluation using only observed transitions."""
    observed = set(visits)
    edges = defaultdict(list)
    for (state, action, nxt), count in counts.items():
        assert action == baseline(state)
        edges[state].append((nxt, count / visits[state], reward_sums[state, action, nxt] / count))
    affected = {s for s in observed if any(n != END and n not in observed for n, _, _ in edges[s])}
    changed = True
    while changed:
        old = len(affected)
        affected.update(s for s in observed if any(n in affected for n, _, _ in edges[s]))
        changed = len(affected) != old
    values = {s: 0. for s in observed}
    converged, delta = False, float("inf")
    for sweep in range(1, MAX_SWEEPS + 1):
        previous = values
        values = {s: sum(p * (r + GAMMA * (0. if n == END else previous.get(n, 0.)))
                         for n, p, r in edges[s]) for s in observed}
        delta = max((abs(values[s] - previous[s]) for s in observed), default=0.)
        if delta < MODEL_TOL:
            converged = True
            break
    # Unknown successors are numerical placeholders only; affected estimates are not reported.
    return values, affected, dict(sweeps=sweep, converged=converged, last_delta=delta,
                                 observed_states=len(observed), affected_states=len(affected))


def fixed_experiments(out):
    directory = out / "fixed"
    directory.mkdir(parents=True, exist_ok=True)
    all_values, convergence, summaries, outcome_rows, cutoff_rows = [], [], [], [], []
    for seed in SEEDS:
        env = env_new()
        path = directory / f"games_seed{seed}.csv.gz"
        wins = losses = draws = complete = 0
        with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS); w.writeheader()
            for game in range(1, 10001):
                observation, _ = env.reset(seed=seed) if game == 1 else env.reset()
                trace, done = play(env, observation, baseline)
                write_trace(w, trace, seed, game)
                if done:
                    complete += 1
                    reward = trace[-1]["reward"]
                    wins += reward == 1; losses += reward == -1; draws += reward == 0
                else:
                    cutoff_rows.append(dict(stage="fixed", seed=seed, epsilon="", game=game,
                                            steps=len(trace), reason="truncated" if trace[-1]["truncated"] else "100-action limit"))
        env.close()
        # All three estimators consume this saved file, with identical game order and exclusions.
        counts, reward_sums, visits = Counter(), defaultdict(float), Counter()
        mc_sum, td, mc_count = defaultdict(float), defaultdict(float), Counter()
        used_games = 0
        with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
            for game, group in groupby(csv.DictReader(f), key=lambda r: int(r["game"])):
                episode = []
                for r in group:
                    state = tuple(json.loads(r["observation"]))
                    nxt = END if r["next_state"] == END else tuple(json.loads(r["next_state"]))
                    episode.append((state, int(r["action"]), float(r["reward"]), nxt))
                if episode[-1][3] == END:
                    used_games += 1
                    for state, action, reward, nxt in episode:
                        key = state, action, nxt
                        counts[key] += 1; reward_sums[key] += reward; visits[state] += 1
                        target = reward + (0. if nxt == END else td[nxt])
                        td[state] += ALPHA * (target - td[state])
                    ret = 0.
                    for state, _, reward, _ in reversed(episode):
                        ret = reward + GAMMA * ret
                        mc_sum[state] += ret; mc_count[state] += 1
                if game in CHECKPOINTS:
                    model, affected, status = model_evaluate(counts, reward_sums, visits)
                    convergence.append(dict(seed=seed, checkpoint=game, complete_games_used=used_games, **status))
                    for state in STATES:
                        n = visits[state]
                        all_values.append(dict(seed=seed, checkpoint=game, player_sum=state[0],
                            dealer_card=state[1], usable_ace=state[2], visits=n,
                            model_value=model.get(state) if n and state not in affected else None,
                            model_status="unobserved" if not n else "missing_successor" if state in affected else "observed",
                            affected_by_missing_successor=state in affected,
                            mc_value=mc_sum[state]/mc_count[state] if mc_count[state] else None,
                            mc_visits=mc_count[state], td_value=td[state] if n else None))
                    for (state, action, nxt), count in sorted(counts.items(), key=str):
                        outcome_rows.append(dict(seed=seed, checkpoint=game, observation=json.dumps(state),
                            action=action, next_state=END if nxt == END else json.dumps(nxt),
                            count=count, pair_count=visits[state], probability=count/visits[state],
                            mean_reward=reward_sums[state,action,nxt]/count))
        assert used_games == complete and all(visits[s] == mc_count[s] for s in visits)
        summaries.append(dict(seed=seed, attempted_games=10000, complete_games=complete,
                              wins=wins, losses=losses, draws=draws, cutoffs=10000-complete,
                              mean_reward=(wins-losses)/complete if complete else None,
                              log_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f"Fixed policy seed {seed}: {complete} complete games; {len(visits)} visited states", flush=True)
    write_csv(directory/"values.csv", all_values)
    for ace in (0,1):
        write_csv(directory/f"values_{'usable_ace' if ace else 'no_usable_ace'}.csv",
                  [r for r in all_values if r["usable_ace"] == ace])
    write_csv(directory/"model_convergence.csv", convergence)
    write_csv(directory/"model_outcomes.csv", outcome_rows)
    write_csv(directory/"summary.csv", summaries)
    write_csv(directory/"cutoffs.csv", cutoff_rows,
              ["stage","seed","epsilon","game","steps","reason"])
    pairs = [dict(seed=r["seed"],checkpoint=r["checkpoint"],player_sum=r["player_sum"],
                  dealer_card=r["dealer_card"],usable_ace=r["usable_ace"],action=a,
                  visits=r["visits"] if a==baseline((r["player_sum"],r["dealer_card"],r["usable_ace"])) else 0,
                  status="observed" if r["visits"] and a==baseline((r["player_sum"],r["dealer_card"],r["usable_ace"])) else "unobserved")
             for r in all_values for a in (0,1)]
    write_csv(directory/"model_pair_coverage.csv", pairs)
    selected = []
    for seed in SEEDS:
        final = [r for r in all_values if r["seed"]==seed and r["checkpoint"]==10000 and r["visits"]]
        for kind,chosen in [("frequent",sorted(final,key=lambda r:r["visits"],reverse=True)[:3]),
                             ("rare",sorted(final,key=lambda r:r["visits"])[:3])]:
            for r in chosen:
                for old in all_values:
                    if (old["seed"],old["player_sum"],old["dealer_card"],old["usable_ace"]) == (seed,r["player_sum"],r["dealer_card"],r["usable_ace"]):
                        selected.append(dict(group=kind, **old))
    write_csv(directory/"frequent_rare_comparison.csv",selected)
    fixed_grids(directory,all_values)
    return all_values, convergence, summaries


def fixed_grids(directory, values):
    for ace in (0,1):
        lines=[f"# Fixed-policy values: usable ace = {ace}","",
               "Cells: value / visit count. NA means unobserved or missing successor information.",""]
        for seed in SEEDS:
            for checkpoint in CHECKPOINTS:
                subset={(r['player_sum'],r['dealer_card']):r for r in values if r['seed']==seed and r['checkpoint']==checkpoint and r['usable_ace']==ace}
                for method in ('model','mc','td'):
                    lines += [f"## Seed {seed}, {checkpoint} games, {method}","",
                              '| Sum / dealer | '+' | '.join(str(d) for d in range(1,11))+' |',
                              '| --- | '+' | '.join(['---']*10)+' |']
                    for p in range(4,22):
                        cells=[]
                        for d in range(1,11):
                            r=subset[p,d];v=r[method+'_value']
                            cells.append(f'{v:.4f} / {r["visits"]}' if v is not None else f'NA / {r["visits"]}')
                        lines.append(f'| {p} | '+' | '.join(cells)+' |')
                    lines.append('')
        (directory/f"grids_{'usable_ace' if ace else 'no_usable_ace'}.md").write_text('\n'.join(lines),encoding='utf-8')


def q_experiments(out):
    directory=out/'q_learning';directory.mkdir(parents=True,exist_ok=True)
    rows,blocks,summaries,cutoffs=[],[],[],[]
    for seed in SEEDS:
        for epsilon in (.2,0.):
            tag=f'seed{seed}_eps{int(epsilon*10)}'
            rng=np.random.default_rng(seed)
            q=defaultdict(lambda:[0.,0.]);visits=Counter()
            env=env_new();episode_rows=[];block=[]
            def choose(state):
                if epsilon > 0 and rng.random() < epsilon:
                    return int(rng.integers(2))
                return greedy(q,state,rng)
            def update(t):
                if t['cutoff']:
                    return  # never treat an artificial cut-off as a terminal outcome
                s,a=t['observation'],t['action'];visits[s,a]+=1
                target=t['reward']+(0. if t['terminated'] else max(q[t['next_state']]))
                q[s][a]+=ALPHA*(target-q[s][a])
            for game in range(1,50001):
                observation,_=env.reset(seed=seed) if game==1 else env.reset()
                trace,done=play(env,observation,choose,update)
                reward=trace[-1]['reward'] if done else None
                episode_rows.append(dict(seed=seed,epsilon=epsilon,game=game,steps=len(trace),
                                         complete=done,reward=reward,cutoff=not done))
                if done: block.append(reward)
                else: cutoffs.append(dict(stage='training',seed=seed,epsilon=epsilon,game=game,
                                           steps=len(trace),reason='truncated' if trace[-1]['truncated'] else '100-action limit'))
                if game%1000==0:
                    blocks.append(dict(seed=seed,epsilon=epsilon,block=game//1000,end_game=game,
                                       complete_games=len(block),cutoffs=1000-len(block),
                                       mean_reward=float(np.mean(block)) if block else None))
                    block=[]
            env.close()
            with gzip.open(directory/f'training_{tag}.csv.gz','wt',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(episode_rows[0]));w.writeheader();w.writerows(episode_rows)
            # Save all candidate observations, including explicitly unvisited combinations.
            table=[]
            for s in STATES:
                values=q.get(s,[0.,0.]);best=max(values)
                actions=[a for a in (0,1) if values[a]==best]
                row=dict(seed=seed,epsilon=epsilon,player_sum=s[0],dealer_card=s[1],usable_ace=s[2],
                         q_stick=values[0],q_hit=values[1],stick_visits=visits[s,0],hit_visits=visits[s,1],
                         stick_status='observed' if visits[s,0] else 'initialized_untried',
                         hit_status='observed' if visits[s,1] else 'initialized_untried',
                         greedy_action='tie' if len(actions)==2 else ('stick' if actions[0]==0 else 'hit'))
                table.append(row);rows.append(row)
            (directory/f'frozen_{tag}.json').write_text(json.dumps(table,indent=1)+'\n',encoding='utf-8')
            complete=[r['reward'] for r in episode_rows if r['complete']]
            summaries.append(dict(seed=seed,epsilon=epsilon,attempted_games=50000,
                                  complete_games=len(complete),cutoffs=50000-len(complete),
                                  mean_training_reward=float(np.mean(complete)),
                                  visited_states=len({s for s,a in visits}),visited_state_actions=len(visits)))
            print(f'Q-learning {tag}: 50000 games complete; {len(visits)} state-action pairs observed',flush=True)
    write_csv(directory/'q_values_counts.csv',rows)
    write_csv(directory/'training_blocks.csv',blocks)
    write_csv(directory/'training_summary.csv',summaries)
    write_csv(directory/'cutoffs.csv',cutoffs,['stage','seed','epsilon','game','steps','reason'])
    for ace in (0,1):
        subset=[r for r in rows if r['usable_ace']==ace]
        write_csv(directory/f"q_values_counts_{'usable_ace' if ace else 'no_usable_ace'}.csv",subset)
        lines=[f'# Greedy policies: usable ace = {ace}','','H = hit, S = stick, T = tie. A zero can be an untried estimate.','']
        for seed in SEEDS:
            for eps in (.2,0.):
                lookup={(r['player_sum'],r['dealer_card']):r for r in subset if r['seed']==seed and r['epsilon']==eps}
                lines += [f'## Seed {seed}, epsilon {eps}','','| Sum / dealer | '+' | '.join(map(str,range(1,11)))+' |','| --- | '+' | '.join(['---']*10)+' |']
                for p in range(4,22):
                    lines.append(f'| {p} | '+' | '.join(dict(hit='H',stick='S',tie='T')[lookup[p,d]['greedy_action']] for d in range(1,11))+' |')
                lines.append('')
        (directory/f"policies_{'usable_ace' if ace else 'no_usable_ace'}.md").write_text('\n'.join(lines),encoding='utf-8')
    return rows,blocks,summaries


def evaluate(out):
    directory=out/'evaluation';directory.mkdir(parents=True,exist_ok=True)
    results,cutoffs=[],[]
    for seed in SEEDS:
        evaluation_seed=seed+1000
        for epsilon in (None,.2,0.):
            frozen_path=None
            if epsilon is None:
                label='baseline';q=None;visited=None
            else:
                label=f'q_eps{int(epsilon*10)}'
                frozen_path=out/'q_learning'/f'frozen_seed{seed}_eps{int(epsilon*10)}.json'
                before=frozen_path.read_bytes()
                table=json.loads(before)
                q={(r['player_sum'],r['dealer_card'],r['usable_ace']):(r['q_stick'],r['q_hit']) for r in table}
                visited={(r['player_sum'],r['dealer_card'],r['usable_ace']) for r in table if r['stick_visits']+r['hit_visits']}
            before_q=dict(q) if q is not None else None
            rng=np.random.default_rng(evaluation_seed)
            env=env_new();episodes=[];wins=losses=draws=unseen=0
            for game in range(1,10001):
                observation,_=env.reset(seed=evaluation_seed) if game==1 else env.reset()
                trace,done=play(env,observation,baseline if q is None else lambda s:greedy(q,s,rng))
                if visited is not None:
                    unseen+=sum(t['observation'] not in visited for t in trace)
                reward=trace[-1]['reward'] if done else None
                if done:
                    wins+=reward==1;losses+=reward==-1;draws+=reward==0
                else: cutoffs.append(dict(stage='evaluation',seed=seed,epsilon='' if epsilon is None else epsilon,game=game,
                                          steps=len(trace),reason='truncated' if trace[-1]['truncated'] else '100-action limit'))
                episodes.append(dict(training_seed=seed,evaluation_seed=evaluation_seed,policy=label,
                                     game=game,steps=len(trace),complete=done,reward=reward,cutoff=not done))
            env.close()
            complete=wins+losses+draws
            if q is not None:
                assert q==before_q and frozen_path.read_bytes()==before,'Evaluation changed the frozen table'
            results.append(dict(training_seed=seed,evaluation_seed=evaluation_seed,policy=label,
                                epsilon='' if epsilon is None else epsilon,wins=wins,losses=losses,draws=draws,
                                cutoffs=10000-complete,complete_games=complete,mean_reward=(wins-losses)/complete if complete else None,
                                unvisited_training_state_steps=unseen))
            with gzip.open(directory/f'games_seed{seed}_{label}.csv.gz','wt',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(episodes[0]));w.writeheader();w.writerows(episodes)
            print(f'Evaluation seed {evaluation_seed}, {label}: mean reward {(wins-losses)/complete:.4f}',flush=True)
    write_csv(directory/'summary.csv',results)
    write_csv(directory/'cutoffs.csv',cutoffs,['stage','seed','epsilon','game','steps','reason'])
    return results


def md_table(rows,fields):
    return '\n'.join(['| '+' | '.join(fields)+' |','| '+' | '.join(['---']*len(fields))+' |']+
                     ['| '+' | '.join(str(r.get(k,'')) for k in fields)+' |' for r in rows])


def report_and_plots(out):
    blocks=read_csv(out/'q_learning/training_blocks.csv')
    evaluation=read_csv(out/'evaluation/summary.csv')
    convergence=read_csv(out/'fixed/model_convergence.csv')
    directory=out/'plots';directory.mkdir(exist_ok=True)
    fig,axes=plt.subplots(3,1,figsize=(9,10),sharex=True)
    for ax,seed in zip(axes,SEEDS):
        for epsilon in (.2,0.):
            subset=[r for r in blocks if int(r['seed'])==seed and float(r['epsilon'])==epsilon]
            ax.plot([int(r['end_game']) for r in subset],[float(r['mean_reward']) for r in subset],label=f'epsilon = {epsilon}')
        ax.set_title(f'Training only: seed {seed}');ax.set_ylabel('Mean reward / 1000 games');ax.grid(alpha=.2);ax.legend()
    axes[-1].set_xlabel('Training games');fig.tight_layout();fig.savefig(directory/'training_rewards.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(3)
    for i,policy in enumerate(('baseline','q_eps2','q_eps0')):
        values=[float(next(r['mean_reward'] for r in evaluation if int(r['training_seed'])==s and r['policy']==policy)) for s in SEEDS]
        ax.bar(x+(i-1)*.25,values,.25,label=policy)
    ax.set_xticks(x,[f'train {s} / eval {s+1000}' for s in SEEDS]);ax.set_ylabel('Mean reward / 10000 new games')
    ax.set_title('Frozen-policy evaluation only');ax.legend();ax.axhline(0,color='black',lw=.5)
    fig.tight_layout();fig.savefig(directory/'evaluation_rewards.png',dpi=160);plt.close(fig)
    differences=[]
    for r in evaluation:
        if r['policy']=='baseline':continue
        base=next(x for x in evaluation if x['training_seed']==r['training_seed'] and x['policy']=='baseline')
        diff=float(r['mean_reward'])-float(base['mean_reward'])
        differences.append(dict(training_seed=r['training_seed'],evaluation_seed=r['evaluation_seed'],policy=r['policy'],
                                baseline_mean=float(base['mean_reward']),q_mean=float(r['mean_reward']),
                                improvement=diff,improved=diff>0))
    write_csv(out/'evaluation/improvement.csv',differences)
    cutoff_count=sum(int(r['cutoffs']) for r in read_csv(out/'fixed/summary.csv'))+sum(int(r['cutoffs']) for r in read_csv(out/'q_learning/training_summary.csv'))+sum(int(r['cutoffs']) for r in evaluation)
    nonconvergence=sum(r['converged']!='True' for r in convergence)
    values=read_csv(out/'fixed/values.csv')
    selected=read_csv(out/'fixed/frequent_rare_comparison.csv')
    lines=['# HW7 Part D results','',
           'The environment is Blackjack-v1 with natural=False and sab=False. Only observations, rewards and public transition results are used.',
           'Discount = 1, TD/Q learning rate = 0.1. The first reset is seeded; later resets continue the same environment sequence.','',
           '## Frozen-policy evaluation','',md_table(evaluation,['training_seed','evaluation_seed','policy','wins','losses','draws','cutoffs','mean_reward']),'',
           'Each policy starts a fresh evaluation environment with the same paired seed. Different actions consume cards differently; these are not identical card-by-card games. Evaluation has no learning or exploratory branch. Greedy ties use a seeded random generator.','',
           '## Improvement over baseline','',md_table(differences,['training_seed','policy','baseline_mean','q_mean','improvement','improved']),'']
    for policy in ('q_eps2','q_eps0'):
        subset=[r for r in differences if r['policy']==policy]
        lines.append(f"{policy}: improved in {sum(r['improved'] for r in subset)} of 3 seeds; mean evaluation reward = {np.mean([r['q_mean'] for r in subset]):.4f}, mean change from baseline = {np.mean([r['improvement'] for r in subset]):+.4f}.")
    lines += ['', 'These finite experiments do not guarantee improvement or establish an optimal strategy. All seeds and both epsilon settings are reported. Training rewards include exploration and are plotted separately from frozen evaluation.','',
              '## Model convergence and missing data','',f'Nonconverged model checkpoints: {nonconvergence} of 9. Tolerance = 1e-6; maximum = 10000 synchronous sweeps.',
              'All three fixed-policy estimators read the same saved games in the same order. Checkpoints occur after 100, 1000 and 10000 attempted games. Unobserved states/pairs remain marked unobserved. The model is built only from observed transitions; no true probabilities or hidden game rules fill gaps.',
              'A zero placeholder may be used during model iteration for an unknown successor. Its effect is propagated backward through observed edges. Affected model values are blank and labeled missing_successor. Complete sampled episodes normally provide each required successor transition, so this issue need not occur in this run.','',
              '## Frequently and rarely visited states','']
    for seed in SEEDS:
        for kind in ('frequent','rare'):
            subset=[r for r in selected if int(r['seed'])==seed and r['group']==kind]
            lines += [f'### Seed {seed}: {kind}','',md_table(subset,['checkpoint','player_sum','dealer_card','usable_ace','visits','model_value','mc_value','td_value']),'']
    lines += ['The selected states are chosen by their visit counts after 10000 games. Earlier rows show how each estimate changes with more data. Rare states can have only a few outcomes and extreme estimates; an estimate may first appear after a later checkpoint. Frequent states have more evidence, but TD with constant alpha remains sensitive to recent outcomes. There is no supplied exact value reference, and the methods need not agree.','',
              '## Interpretation','',
              'Model-based learning estimates transition probabilities and mean rewards, then evaluates the fixed policy. Monte Carlo averages every-visit full returns. TD updates state values after each observed transition. These three methods predict the value of the supplied hit-below-20 policy. Q-learning estimates action values and chooses actions; its update uses the maximum over both next-state actions.',
              'For a terminal transition, continuation is zero: the TD/Q target is the observed reward. Usable aces change the effect of a hit because an ace counted as 11 can become 1. Therefore values and policies are separated by the usable-ace flag.',
              'Epsilon 0.2 explores uniformly over stick and hit. Epsilon 0 has no exploration branch but can still choose different actions when greedy values tie. Untried Q entries remain initialized zeros and are labeled initialized_untried, not learned evidence. Limited coverage can produce poor greedy choices.', '',
              '## Safety limit and exclusions','',f'Total recorded cut-offs across fixed collection, Q training and evaluation: {cutoff_count}.',
              'Every game has a 100-player-action limit. Cut-offs are recorded separately and never counted as wins, losses or draws. Entire incomplete fixed-policy games are excluded for all three estimators, especially Monte Carlo; mean rewards use completed games. Q-learning retains earlier valid updates but skips the final artificial cut-off transition. Cut-off CSVs give game IDs and reasons; an empty CSV means none occurred.', '',
              '## Files and commands','',
              '`python part_d_blackjack.py --stage all` runs collection, estimation, training, frozen evaluation and reports.',
              'Stages can also be run separately with --stage fixed, --stage q, or --stage evaluate. The evaluate stage also regenerates plots and this report. Versions and parameters are saved in run_info.json.','',
              'Fixed-policy observations and counts include sums below 12; grids cover sums 4-21. This is an encoding grid, not a claim that every ace/sum combination is reachable. Blank entries are unobserved. Grid cells show value / count. Full-precision CSVs accompany rounded display grids.', '',
              '## Source','', '[Gymnasium Blackjack documentation](https://gymnasium.farama.org/environments/toy_text/blackjack/).']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return differences,cutoff_count,nonconvergence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','fixed','q','evaluate'],default='all')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args();root=args.root.resolve();out=root/'outputs/simulated-games';out.mkdir(parents=True,exist_ok=True)
    if args.stage in ('all','fixed'):fixed_experiments(out)
    if args.stage in ('all','q'):q_experiments(out)
    if args.stage in ('all','evaluate'):
        evaluate(out)
        differences,cutoffs,nonconvergence=report_and_plots(out)
        print(f'Finished: cut-offs={cutoffs}, nonconverged model checkpoints={nonconvergence}',flush=True)
    info=dict(python=platform.python_version(),gymnasium=version('gymnasium'),numpy=version('numpy'),
              matplotlib=version('matplotlib'),environment='Blackjack-v1',natural=False,sab=False,
              seeds=list(SEEDS),evaluation_seeds=[s+1000 for s in SEEDS],gamma=GAMMA,alpha=ALPHA,
              fixed_games_per_seed=10000,checkpoints=list(CHECKPOINTS),q_games_per_seed_per_epsilon=50000,
              epsilons=[.2,0.],evaluation_games_per_policy_per_seed=10000,action_limit=LIMIT,
              model_tolerance=MODEL_TOL,max_model_sweeps=MAX_SWEEPS,
              action_rng='numpy.random.default_rng seeded with training/evaluation seed',
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),last_stage=args.stage)
    (out/'run_info.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print('Saved outputs to',out,flush=True)


if __name__=='__main__':main()
