"""CSS4007 HW7 Part C: replay the supplied histories, without simulation.

Run: python part_c_replay.py
Only the Python standard library is required.
"""

import argparse
import csv
import hashlib
import io
import json
import platform
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

ALPHA, GAMMA, TOL = 0.1, 1.0, 1e-12
ACTIONS = (0, 1)  # stick, hit
ACTION_NAMES = {0: "stick", 1: "hit"}
END = "END"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_inputs(root):
    states = {r["label"]: (int(r["player_sum"]), int(r["dealer_showing"]),
                            bool(int(r["usable_ace"])))
              for r in read_csv(root / "data/states.csv")}
    games = defaultdict(list)
    rows = []
    for r in read_csv(root / "data/paper-games.csv"):
        t = {k: int(r[k]) for k in ("game", "step", "action", "reward")}
        t.update(state=r["state"], next_state=r["next_state"],
                 terminated=r["terminated"].lower() == "true")
        if t["state"] not in states or t["action"] not in ACTIONS:
            raise ValueError("Unknown state or action in supplied histories")
        if t["terminated"] != (t["next_state"] == END):
            raise ValueError("Terminal transitions must lead to END")
        if not t["terminated"] and t["next_state"] not in states:
            raise ValueError("Unknown successor")
        expected_action = 1 if states[t["state"]][0] < 20 else 0
        if t["action"] != expected_action:
            raise ValueError("History does not follow the specified fixed policy")
        games[t["game"]].append(t)
        rows.append(t)
    if list(games) != [1, 2, 3, 4] or len(rows) != 8:
        raise ValueError("Expected the four supplied games and eight transitions")
    for game in games.values():
        if [t["step"] for t in game] != list(range(1, len(game) + 1)):
            raise ValueError("Incorrect step order")
        if not game[-1]["terminated"] or any(t["terminated"] for t in game[:-1]):
            raise ValueError("Incomplete or incorrectly terminated game")
        if any(a["next_state"] != b["state"] for a, b in zip(game, game[1:])):
            raise ValueError("Discontinuous history")
    return states, rows, list(games.values())


def model_based(states, rows):
    pair_counts = Counter((t["state"], t["action"]) for t in rows)
    counts, reward_sums = Counter(), defaultdict(float)
    for t in rows:
        key = (t["state"], t["action"], t["next_state"])
        counts[key] += 1
        reward_sums[key] += t["reward"]
    outcomes, by_pair = [], defaultdict(list)
    for (s, a, nxt), count in sorted(counts.items()):
        row = dict(state=s, action=ACTION_NAMES[a], next_state=nxt,
                   count=count, pair_count=pair_counts[s, a],
                   probability=count / pair_counts[s, a],
                   mean_reward=reward_sums[s, a, nxt] / count)
        outcomes.append(row)
        by_pair[s, a].append(row)
    coverage = [dict(state=s, action=ACTION_NAMES[a],
                     count=pair_counts[s, a],
                     status="observed" if pair_counts[s, a] else "unobserved")
                for s in states for a in ACTIONS]
    values = {s: 0.0 for s in states}
    sweeps = []
    for sweep in (1, 2):
        previous = values.copy()  # synchronous: never use this sweep's values
        values = {}
        for s, observation in states.items():
            action = 1 if observation[0] < 20 else 0
            if (s, action) not in by_pair:
                raise ValueError("The fixed policy has an unobserved pair")
            values[s] = sum(o["probability"] * (o["mean_reward"] +
                            GAMMA * (0.0 if o["next_state"] == END else
                                     previous[o["next_state"]]))
                            for o in by_pair[s, action])
            sweeps.append(dict(sweep=sweep, state=s, value=values[s]))
    return outcomes, coverage, sweeps


def monte_carlo(states, games):
    returns, samples = [], defaultdict(list)
    for game in games:
        total = 0.0
        reverse_rows = []
        for t in reversed(game):
            total = t["reward"] + GAMMA * total
            samples[t["state"]].append(total)
            reverse_rows.append(dict(game=t["game"], step=t["step"],
                                     state=t["state"], return_value=total))
        returns.extend(reversed(reverse_rows))
    values = [dict(state=s, visits=len(samples[s]),
                   return_sum=sum(samples[s]),
                   value=sum(samples[s]) / len(samples[s]) if samples[s] else None)
              for s in states]
    return returns, values


def temporal_difference(states, rows):
    values = {s: 0.0 for s in states}
    updates, snapshots = [], []
    for pass_number in (1, 2):
        for update, t in enumerate(rows, 1):
            s, nxt, reward = t["state"], t["next_state"], t["reward"]
            old = values[s]
            successor = 0.0 if t["terminated"] else values[nxt]
            target = reward + GAMMA * successor
            values[s] = old + ALPHA * (target - old)
            updates.append(dict(pass_number=pass_number, update=update,
                                game=t["game"], step=t["step"], state=s,
                                next_state=nxt, old_value=old, reward=reward,
                                successor_value=successor, target=target,
                                new_value=values[s]))
        snapshots.extend(dict(pass_number=pass_number, state=s, value=values[s])
                         for s in states)
    return updates, snapshots


def q_learning(states, rows):
    q = {(s, a): 0.0 for s in states for a in ACTIONS}  # fresh, independent table
    counts = Counter((t["state"], t["action"]) for t in rows)
    updates, snapshots = [], []
    for pass_number in (1, 2):
        for update, t in enumerate(rows, 1):
            s, a, nxt, reward = t["state"], t["action"], t["next_state"], t["reward"]
            old = q[s, a]
            successor = 0.0 if t["terminated"] else max(q[nxt, b] for b in ACTIONS)
            target = reward + GAMMA * successor
            q[s, a] = old + ALPHA * (target - old)
            updates.append(dict(pass_number=pass_number, update=update,
                                game=t["game"], step=t["step"], state=s,
                                action=ACTION_NAMES[a], next_state=nxt,
                                old_value=old, reward=reward,
                                max_successor_q=successor, target=target,
                                new_value=q[s, a]))
        snapshots.extend(dict(pass_number=pass_number, state=s,
                              action=ACTION_NAMES[a], value=q[s, a])
                         for s in states for a in ACTIONS)
    final = []
    for s in states:
        best = max(q[s, a] for a in ACTIONS)
        greedy = [ACTION_NAMES[a] for a in ACTIONS if q[s, a] == best]
        final.append(dict(state=s, q_hit=q[s, 1], q_stick=q[s, 0],
                          hit_observations=counts[s, 1],
                          stick_observations=counts[s, 0],
                          greedy_action="tie: stick / hit" if len(greedy) == 2 else greedy[0]))
    return updates, snapshots, final


def measurements(tables):
    """Identify every numeric result for comparison to an independent reference."""
    result = {}

    def put(method, item, stage, metric, value):
        key = (method, item, stage, metric)
        if key in result:
            raise ValueError(f"Duplicate result: {key}")
        result[key] = value

    for r in tables["model_outcomes"]:
        for field in ("count", "pair_count", "probability", "mean_reward"):
            put("Model-based", f'{r["state"]}/{r["action"]}',
                f'transition to {r["next_state"]}', field, r[field])
    for r in tables["model_sweeps"]:
        put("Model-based", r["state"], f'sweep {r["sweep"]}', "value", r["value"])
    for r in tables["mc_returns"]:
        put("Monte Carlo", r["state"], f'game {r["game"]} step {r["step"]}',
            "return", r["return_value"])
    for r in tables["mc_values"]:
        for field in ("visits", "return_sum", "value"):
            put("Monte Carlo", r["state"], "pass 1 final", field, r[field])
    for method, table, successor in (("TD(0)", "td_updates", "successor_value"),
                                      ("Q-learning", "q_updates", "max_successor_q")):
        for r in tables[table]:
            item = r["state"] + ("/" + r["action"] if method == "Q-learning" else "")
            stage = f'pass {r["pass_number"]} update {r["update"]}'
            for field in ("old_value", "reward", successor, "target", "new_value"):
                put(method, item, stage, field, r[field])
    for method, table in (("TD(0)", "td_values"), ("Q-learning", "q_values")):
        for r in tables[table]:
            item = r["state"] + ("/" + r["action"] if method == "Q-learning" else "")
            put(method, item, f'pass {r["pass_number"]} final', "value", r["value"])
    return result


def compare_to_paper(tables, reference_path):
    expected = {}
    for r in read_csv(reference_path):
        key = tuple(r[k] for k in ("method", "item", "stage", "metric"))
        if key in expected:
            raise ValueError(f"Duplicate paper reference: {key}")
        expected[key] = float(r["paper_result"])
    actual = measurements(tables)
    if actual.keys() != expected.keys():
        raise ValueError(f"Reference coverage mismatch. Missing: {actual.keys() - expected.keys()}; "
                         f"extra: {expected.keys() - actual.keys()}")
    comparison = []
    for key, value in actual.items():
        paper = expected[key]
        difference = value - paper
        ok = abs(difference) <= TOL
        comparison.append(dict(zip(("method", "item", "stage", "metric"), key),
                               paper_result=paper, program_result=value,
                               difference=difference, matches=ok,
                               explanation=("Exact match" if difference == 0 else
                                            "Floating-point roundoff within tolerance" if ok else
                                            "Check original paper and code; retain originals")))
    return comparison


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(title, rows):
    print("\n" + title)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    print(stream.getvalue(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    reference = args.reference or root / "paper_reference.csv"
    out = root / "outputs/paper-replay"
    out.mkdir(parents=True, exist_ok=True)
    states, rows, games = load_inputs(root)
    outcomes, coverage, sweeps = model_based(states, rows)
    mc_returns, mc_values = monte_carlo(states, games)
    td_updates, td_values = temporal_difference(states, rows)
    q_updates, q_values, q_final = q_learning(states, rows)
    tables = dict(model_outcomes=outcomes, model_coverage=coverage, model_sweeps=sweeps,
                  mc_returns=mc_returns, mc_values=mc_values, td_updates=td_updates,
                  td_values=td_values, q_updates=q_updates, q_values=q_values, q_final=q_final)
    tables["paper_comparison"] = compare_to_paper(tables, reference)
    for name, values in tables.items():
        write_csv(out / (name + ".csv"), values)
    comparisons = tables["paper_comparison"]
    failures = sum(not r["matches"] for r in comparisons)
    max_difference = max(abs(r["difference"]) for r in comparisons)
    metadata = dict(python=platform.python_version(), dependencies="Python standard library only",
                    gamma=GAMMA, alpha=ALPHA, initial_values=0,
                    model_sweeps=2, mc_passes=1, td_passes=2, q_passes=2,
                    games=len(games), transitions=len(rows), tolerance=TOL,
                    comparisons=len(comparisons), failures=failures,
                    max_absolute_difference=max_difference,
                    reference_source="Numeric Part B solution supplied in this conversation; "
                                     "handwritten photos have not been inspected",
                    input_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                  for name in ("data/paper-games.csv", "data/states.csv",
                                               "paper_reference.csv")})
    (out / "run_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log = io.StringIO()
    with redirect_stdout(log):
        print("HW7 PART C: EXACT SUPPLIED-HISTORY REPLAY")
        print(json.dumps(metadata, indent=2))
        for name, values in tables.items():
            print_table(name, values)
        print(f"\n{'PASS' if failures == 0 else 'FAIL'}: {len(comparisons)} numeric comparisons; "
              f"{failures} mismatches; max absolute difference = {max_difference!r}")
    (out / "replay.txt").write_text(log.getvalue(), encoding="utf-8")
    print(log.getvalue(), end="")
    explanation = f"""# Part C results

The program reads the supplied CSV histories: four games, eight transitions.
It uses gamma = 1, alpha = 0.1, zero initialization, two synchronous
model-based sweeps, one every-visit Monte Carlo pass and two TD/Q passes.

Comparison: {len(comparisons)} numeric checks, {failures} mismatches at tolerance {TOL}.
Maximum absolute difference: {max_difference!r}. Small differences within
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
"""
    (out / "explanation.md").write_text(explanation, encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
