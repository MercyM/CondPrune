"""Paired, equal-cost Scout versus Hunter message interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from baselines import greedy
from evaluate import fingerprint
from pp_routing import RoutedQ, capture_ready, prey_visible
from predator_prey import HeterogeneousPredatorPrey
from train import read, write


def init_worker(model):
    global policy
    policy = model


def reset(world):
    env = HeterogeneousPredatorPrey(17, grid_size=policy.side, miss_penalty=policy.miss_penalty,
                                   prey_count=policy.prey_count, episode_limit=policy.episode_limit)
    env.reset(world["seed"])
    last = torch.zeros(1, 1, policy.n, policy.actions)
    return env, last


def decision(env, last, memory):
    obs = torch.from_numpy(env.get_obs())[None, None]
    legal = torch.from_numpy(env.get_avail_actions())[None, None]
    h, memory, packets, _, first, remaining, _, extra, _ = policy.routed(obs, last, legal, memory=memory)
    return obs, legal, h, memory, packets, first, remaining, extra


def act(h, packets, legal, route):
    return greedy(policy.q(h, packets, route), legal)[0, 0]


def advance(env, last, actions):
    last.zero_().scatter_(-1, actions.reshape(1, 1, -1, 1), 1)
    return env.step(actions.tolist())


@torch.no_grad()
def collect(world):
    env, last = reset(world)
    memory = None
    groups = {"unseen": [], "seen": []}
    while True:
        obs, legal, h, memory, packets, first, _, extra = decision(env, last, memory)
        seen = prey_visible(obs)[0, 0]
        for i in range(2, policy.n):
            groups["seen" if seen[i] else "unseen"].append((env.steps, i))
        _, done, _ = advance(env, last, act(h, packets, legal, first | extra))
        if done:
            return groups


def select_cases(worlds, opportunities, size):
    rng = random.Random(170903)
    cases = []
    for group in ("unseen", "seen"):
        queues = [list(row[group]) for row in opportunities]
        for queue in queues:
            rng.shuffle(queue)
        round_ids = list(range(len(worlds)))
        rng.shuffle(round_ids)
        selected = 0
        while selected < size and any(queues):
            for index in round_ids:
                if queues[index]:
                    t, i = queues[index].pop()
                    peers = policy.peers[i].tolist()
                    peers.remove((i+1) % policy.n)
                    j_scout = rng.choice([j for j in peers if j < 2])
                    j_hunter = rng.choice([j for j in peers if j >= 2])
                    cases.append((worlds[index], group, t, i, j_scout, j_hunter))
                    selected += 1
                    if selected == size:
                        break
    return cases


@torch.no_grad()
def replay(case):
    world, group, t, i, j_scout, j_hunter = case
    env, last = reset(world)
    memory = None
    for _ in range(t):
        _, legal, h, memory, packets, first, _, extra = decision(env, last, memory)
        _, done, _ = advance(env, last, act(h, packets, legal, first | extra))
        assert not done
    obs, legal, h, memory, packets, first, _, extra = decision(env, last, memory)
    seen = prey_visible(obs)
    condition = seen if group == "seen" else ~seen
    assert condition[0, 0, i]
    base_route = first | extra
    slots = [policy.peers[i].tolist().index(j) for j in (j_scout, j_hunter)]
    # Hold all other edge assignments fixed and give one slot to either sender.
    base_route[0, 0, i, slots] = False
    row = dict(world=world["index"], condition=group, step=t, receiver=i, scout=j_scout, hunter=j_hunter,
               anchor=(i+1) % policy.n, branching_state=fingerprint(env),
               capture_ready=bool(capture_ready(obs, legal)[0, 0, i]))
    for role, slot in zip(("scout_branch", "hunter_branch"), slots):
        branch = copy(env)
        branch.predators = list(env.predators)
        branch.prey = list(env.prey)
        current_last = last.clone()
        branch_memory = memory
        route = base_route.clone()
        route[0, 0, i, slot] = True
        first_action = act(h, packets, legal, route)
        score, done, info = advance(branch, current_last, first_action)
        while not done:
            _, legal2, h2, branch_memory, packets2, first2, _, extra2 = decision(branch, current_last, branch_memory)
            reward, done, info = advance(branch, current_last, act(h2, packets2, legal2, first2 | extra2))
            score += reward
        row[role] = dict(return_from_branch=score, receiver_action=int(first_action[i]),
                         actions=first_action.tolist(), captured=info["captured"], packets=int(route.sum()))
    assert row["scout_branch"]["packets"] == row["hunter_branch"]["packets"]
    return row


def summarize(rows):
    results = {}
    for condition in ("unseen", "seen"):
        subset = [row for row in rows if row["condition"] == condition]
        if not subset:
            results[condition] = dict(states=0, worlds=0)
            continue
        s, h = ([row[name] for row in subset] for name in ("scout_branch", "hunter_branch"))
        delta = np.array([u["return_from_branch"]-v["return_from_branch"] for u, v in zip(s, h)])
        worlds = sorted({r["world"] for r in subset})
        indices = np.asarray([r["world"] for r in subset])
        by_world = np.array([(delta[indices == i].sum(), (indices == i).sum()) for i in worlds])
        sample = np.random.default_rng(17).integers(len(worlds), size=(3000, len(worlds)))
        totals = by_world[sample].sum(1)
        results[condition] = dict(
            states=len(subset), worlds=len(worlds), ready=sum(r["capture_ready"] for r in subset),
            scout_return=float(np.mean([a["return_from_branch"] for a in s])),
            hunter_return=float(np.mean([a["return_from_branch"] for a in h])),
            scout_minus_hunter=float(delta.mean()), paired_ci95=np.quantile(totals[:, 0]/totals[:, 1], [.025, .975]).tolist(),
            receiver_action_changed=sum(a["receiver_action"] != b["receiver_action"] for a, b in zip(s, h))/len(s),
            nonzero_delta=int(np.count_nonzero(delta)),
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = read(args.root / "paired/result.json")
    source = args.root / "signaling_gate"
    path = source / "checkpoint.th"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == results["arms"]["signaling_gate"]["train"]["sha256"]
    model = RoutedQ(read(source / "config.json")["info"], "signaling_gate", "global")
    model.load_state_dict(torch.load(path, map_location="cpu")["agent"])
    threshold = results["gate_threshold"]
    model.gate_threshold = float("inf") if threshold == "all_closed" else threshold
    model.eval()
    init_worker(model)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(model,)) as pool:
        opportunities = list(pool.map(collect, results["worlds"]))
        cases = select_cases(results["worlds"], opportunities, 100)
        rows = list(pool.map(replay, cases))
    out = args.root / "replay"
    out.mkdir(exist_ok=True)
    write(out / "pairs.json", rows)
    write(out / "result.json", summarize(rows))


if __name__ == "__main__":
    main()
