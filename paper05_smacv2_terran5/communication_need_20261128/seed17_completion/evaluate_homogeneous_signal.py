"""Evaluate warm-started signaling against the six archived PP policies."""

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
from evaluate_pp_budget import calibrate_signaling
from pp_routing import RoutedQ, capture_ready, prey_visible
from predator_prey import PredatorPrey
from train import read, write


ARMS = ("zero", "full", "fixed1", "random2", "sms2", "condgate", "signaling_gate")


def init_worker(model):
    global policy
    policy = model


def reset(world):
    env = PredatorPrey(17)
    env.reset(world["seed"])
    return env, torch.zeros(1, 1, policy.n, policy.actions)


def decision(env, last, memory):
    obs = torch.from_numpy(env.get_obs())[None, None]
    legal = torch.from_numpy(env.get_avail_actions())[None, None]
    h, memory, packets, _, first, remaining, _, extra, _ = policy.routed(obs, last, legal, memory=memory)
    route = first | extra
    q = policy.q(h, packets, route)
    return obs, legal, h, memory, packets, first, remaining, route, q


def advance(env, last, actions):
    last.zero_().scatter_(-1, actions.unsqueeze(-1), 1)
    return env.step(actions[0, 0].tolist())


@torch.no_grad()
def evaluate_world(world):
    env, last = reset(world)
    initial = fingerprint(env)
    memory = None
    score, sent = 0., 0
    stats = [[0, 0.], [0, 0.]]
    frames, opportunities = [], []
    for t in range(env.episode_limit):
        obs, legal, h, memory, packets, first, remaining, route, q = decision(env, last, memory)
        signals = policy.signal(h)[0, 0]
        sees = prey_visible(obs)[0, 0]
        for row, mask in zip(stats, (~sees, sees)):
            row[0] += int(mask.sum())
            row[1] += float(signals[mask].double().sum())
        for i in range(policy.n):
            if not sees[i]:
                available = policy.peers[i, remaining[0, 0, i]].tolist()
                ordered = [(j, k) for j in available for k in available if sees[j] and not sees[k]]
                if ordered:
                    opportunities.append((t, i, ordered,
                                          [(j, k) for j, k in ordered if signals[j] > signals[k]]))
        actions = greedy(q, legal)
        frame = dict(step=t, predators=list(env.predators), prey=list(env.prey), signal=signals.tolist(),
                     seen=sees.tolist(), ready=capture_ready(obs, legal)[0, 0].tolist(),
                     edges=route[0, 0].tolist(), q=q[0, 0].tolist(), legal=legal[0, 0].tolist(),
                     actions=actions[0, 0].tolist())
        reward, done, info = advance(env, last, actions)
        frame["reward"] = reward
        frames.append(frame)
        sent += int(route.sum())
        score += reward
        if done:
            return dict(initial=initial, score=score, steps=t+1, bytes=60*(t+1)+32*sent,
                        captured=info["captured"], won=info["battle_won"], signal_stats=stats,
                        opportunities=opportunities, frames=frames)
    raise RuntimeError("Expected terminal Predator–Prey state by time limit")


def cases_for(worlds, trials, limit):
    rng = random.Random(170905)
    available = []
    for trial in trials:
        rows = [entry for entry in trial["opportunities"] if entry[3]]
        rng.shuffle(rows)
        available.append(rows)
    cases = []
    order = list(range(len(worlds)))
    rng.shuffle(order)
    while len(cases) < limit and any(available):
        for k in order:
            if available[k]:
                t, i, _, choices = available[k].pop()
                high, low = rng.choice(choices)
                cases.append((worlds[k], t, i, high, low))
                if len(cases) == limit:
                    break
    return cases


@torch.no_grad()
def swap(case):
    world, t, i, high, low, *variant = case
    reverse = bool(variant)
    env, last = reset(world)
    memory = None
    for _ in range(t):
        _, avail, _, memory, _, _, _, _, q = decision(env, last, memory)
        assert not advance(env, last, greedy(q, avail))[1]
    obs, legal, h, memory, packets, first, remaining, route, _ = decision(env, last, memory)
    sees = prey_visible(obs)[0, 0]
    signals = policy.signal(h)[0, 0]
    assert signals[high] > signals[low]
    if reverse:
        assert sees[i] and not sees[high] and sees[low]
    else:
        assert not sees[i] and sees[high] and not sees[low]
    slots = [policy.peers[i].tolist().index(j) for j in (high, low)]
    assert all(bool(remaining[0, 0, i, s]) for s in slots)
    route[0, 0, i, slots] = False
    row = dict(world=world["index"], step=t, receiver=i, high=high, low=low, anchor=(i+1)%policy.n,
               high_signal=float(signals[high]), low_signal=float(signals[low]),
               state=fingerprint(env), predators=list(env.predators), prey=list(env.prey))
    for name, slot in zip(("high_branch", "low_branch"), slots):
        branch = copy(env)
        branch.predators, branch.prey = list(env.predators), list(env.prey)
        branch_last, branch_memory = last.clone(), memory
        mask = route.clone()
        mask[0, 0, i, slot] = True
        q = policy.q(h, packets, mask)
        prefs = q[0, 0, i].masked_fill(~legal[0, 0, i], -torch.inf).softmax(-1).tolist()
        first_action = greedy(q, legal)
        positions = [list(env.predators)]
        score, done, info = advance(branch, branch_last, first_action)
        positions.append(list(branch.predators))
        while not done:
            _, avail, _, branch_memory, _, _, _, _, v = decision(branch, branch_last, branch_memory)
            reward, done, info = advance(branch, branch_last, greedy(v, avail))
            score += reward
            if len(positions) < 6:
                positions.append(list(branch.predators))
        row[name] = dict(returns=score, captured=info["captured"], action=int(first_action[0, 0, i]),
                         preferences=prefs, trajectory=positions, packets=int(mask.sum()))
    assert row["high_branch"]["packets"] == row["low_branch"]["packets"]
    return row


def summarize_swaps(rows):
    if not rows:
        return dict(states=0)
    diff = np.array([r["high_branch"]["returns"]-r["low_branch"]["returns"] for r in rows])
    worlds = sorted({r["world"] for r in rows})
    ids = np.array([r["world"] for r in rows])
    by_world = np.array([(diff[ids==i].sum(), (ids==i).sum()) for i in worlds])
    sample = np.random.default_rng(17).integers(len(worlds), size=(3000, len(worlds)))
    totals = by_world[sample].sum(1)
    return dict(states=len(rows), worlds=len(worlds),
                changed=sum(r["high_branch"]["action"]!=r["low_branch"]["action"] for r in rows),
                reward_high=float(np.mean([r["high_branch"]["returns"] for r in rows])),
                reward_low=float(np.mean([r["low_branch"]["returns"] for r in rows])),
                delta=float(diff.mean()), ci95=np.quantile(totals[:, 0]/totals[:, 1], [.025, .975]).tolist(),
                positive=int((diff>0).sum()), tied=int((diff==0).sum()), negative=int((diff<0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("warm", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    src = args.root/"signaling_gate"
    done, cfg = read(src/"done.json"), read(src/"config.json")
    old = read(args.original/"inputs.json")
    warm = read(args.warm/"result.json")
    assert done["steps"] == 300_000 and cfg["seed"] == 17 and not cfg["heterogeneous"]
    assert cfg["warm_source"]["sha256"] == old["trains"]["full"]["sha256"]
    assert warm["arms"]["full"]["train"]["sha256"] == old["trains"]["full"]["sha256"]
    path = src/"checkpoint.th"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == done["sha256"]
    model = RoutedQ(cfg["info"], "signaling_gate", "global").eval()
    model.load_state_dict(torch.load(path, map_location="cpu")["agent"])
    calibration = calibrate_signaling(model)
    worlds = old["worlds"]
    assert worlds == warm["worlds"] == [dict(index=i, seed=82517000+i) for i in range(128)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(model,)) as pool:
        trials = list(pool.map(evaluate_world, worlds))
        cases = cases_for(worlds, trials, 100)
        branches = list(pool.map(swap, cases))
    out = args.root/"paired"
    out.mkdir(exist_ok=True)
    metrics, rows = {}, []
    opportunities = sum(len(t["opportunities"]) for t in trials)
    ordered = sum(bool(x[3]) for t in trials for x in t["opportunities"])
    for i, t in enumerate(trials):
        base = read(args.original/f"{i:03}.json")
        previous = read(args.warm/f"{i:03}.json")
        row = dict(index=i, zero=base["zero"], **{a: previous[a] for a in ARMS[1:-1]}, signaling_gate=t)
        assert len({row[a]["initial"] for a in ARMS}) == 1
        rows.append(row)
        write(out/f"{i:03}.json", row)
    for arm in ARMS:
        data = [row[arm] for row in rows]
        metrics[arm] = dict(captured=sum(r["captured"] for r in data), won=sum(r["won"] for r in data),
                            mean_return=sum(r["score"] for r in data)/len(data),
                            bytes_per_team_step=sum(r["bytes"] for r in data)/sum(r["steps"] for r in data))
    signals = {}
    sums = np.array([r["signal_stats"] for r in trials]).sum(0)
    for group, (n, s) in zip(("unseen", "seen"), sums):
        signals[group] = dict(count=int(n), mean=float(s/n) if n else None)
    method = metrics["signaling_gate"]
    eligible = method["bytes_per_team_step"] <= 384 and (method["captured"] > 307 or
               (method["bytes_per_team_step"] < 320 and method["captured"] >= 295))
    write(out/"swaps.json", branches)
    write(out/"result.json", dict(arms=metrics, signals=signals, swaps=summarize_swaps(branches),
                                 potential_decisions=opportunities, correctly_ordered_decisions=ordered,
                                 plot_eligible=eligible, calibration=calibration, train=done))


if __name__ == "__main__":
    main()
