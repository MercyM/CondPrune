"""Locked Listener–Speaker rollouts and same-state routing interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import torch

from baselines import greedy
from listener_baselines import ARMS, PACKET_BYTES, SIGNAL_BYTES, TEAM_BUDGET, ListenerQ, ListenerSpeaker
from train import read, write


def positions(env):
    return [p.position for p in env.env.players], [s.position for s in env.env.speakers]


def calculate(env, model, memory, last, rng):
    obs = torch.from_numpy(env.get_obs())[None, None]
    legal = torch.from_numpy(env.get_avail_actions())[None, None]
    h, memory = model.hidden(obs, last, memory)
    packets = model.packets(torch.from_numpy(env.get_msg())[None, None])
    noise = torch.rand(packets.shape[:-1], generator=rng) if model.arm == "random2" else None
    route, _, _ = model.route(h, legal, packets, noise)
    q = model.q(h, packets, route)
    return h, memory, packets, legal, route, q


def choose(env, legal, q, last):
    action = greedy(q, legal)
    last.zero_().scatter_(-1, action.unsqueeze(-1), 1)
    return action[0, 0].tolist(), env.step(action[0, 0].tolist())


def branch(env, model, last, memory, h, packets, legal, route, listener, speaker):
    other = deepcopy(env)
    last = last.clone()
    mask = route.clone()
    decoy = (listener + 1) % model.n
    mask[0, 0, listener, [listener, decoy]] = False
    mask[0, 0, listener, speaker] = True
    q = model.q(h, packets, mask)
    preferences = q[0, 0, listener].masked_fill(~legal[0, 0, listener], -torch.inf).softmax(-1).tolist()
    trajectory = [positions(other)[0]]
    actions, (score, done, info) = choose(other, legal, q, last)
    for step in range(1, 6):
        trajectory.append(positions(other)[0])
        if done or step == 5:
            break
        _, memory, _, avail, _, current = calculate(other, model, memory, last, None)
        _, (reward, done, info) = choose(other, avail, current, last)
        score += reward
    return dict(speaker=speaker, action=actions[listener], preferences=preferences, trajectory=trajectory,
                return_first_five=score, packets=int(mask.sum()))


@torch.no_grad()
def episode(seed, model, trace=False):
    env = ListenerSpeaker(17)
    env.reset(seed)
    start = positions(env)
    stamp = hashlib.sha256(np.asarray(start, dtype="<i4").tobytes()).hexdigest()
    rng = torch.Generator().manual_seed(seed+3817)
    last = torch.zeros(1, 1, model.n, model.actions)
    memory, score, team_bytes = None, 0., 0
    frames, swaps = [], {}
    for t in range(env.get_env_info()["episode_limit"]):
        h, memory, packets, legal, route, q = calculate(env, model, memory, last, rng)
        team_bytes += int(route.sum()) * PACKET_BYTES
        if model.arm == "signaling_gate":
            team_bytes += SIGNAL_BYTES
        if trace:
            listeners, speakers = positions(env)
            actions = greedy(q, legal)[0, 0]
            frames.append(dict(step=t, listeners=list(listeners), speakers=list(speakers),
                               edges=route[0, 0].tolist(), signal=model.signal_values(packets)[0, 0].tolist(),
                               q=q[0, 0].tolist(), legal=legal[0, 0].tolist(), actions=actions.tolist()))
            for i, (p, s) in enumerate(zip(listeners, speakers)):
                distance = abs(p[0]-s[0])+abs(p[1]-s[1])
                condition = "far" if distance >= 4 else "near" if distance == 1 else None
                if condition is None or condition in swaps:
                    continue
                matched = branch(env, model, last, memory, h, packets, legal, route, i, i)
                distractor = branch(env, model, last, memory, h, packets, legal, route, i, (i+1) % model.n)
                assert matched["packets"] == distractor["packets"]
                swaps[condition] = dict(step=t, listener=i, speakers=list(speakers),
                                        matched=matched, distractor=distractor)
        _, (reward, done, info) = choose(env, legal, q, last)
        score += reward
        if done:
            stats = dict(seed=seed, initial=stamp, score=score, steps=t+1, bytes=team_bytes,
                         matched=info["matched"], won=info["battle_won"])
            if trace:
                stats.update(frames=frames, swaps=swaps, terminal_listeners=positions(env)[0])
            return stats
    raise RuntimeError("The Listener–Speaker episode did not terminate")


def set_budget(model):
    # Calibrate operating point using independent development starts only.
    dev = range(82_719_000, 82_719_024)
    measurements = []
    tested = []
    for threshold in (0., -.25, -.5, -1., -2., -4., -8., .25, .5, 1., 2., 4., 8., 16., 64., 1e6):
        model.gate_threshold = threshold
        rows = [episode(seed, model) for seed in dev]
        rate = sum(row["bytes"] for row in rows)/sum(row["steps"] for row in rows)
        measurements.append(dict(threshold=threshold, bytes=rate))
        tested.append((rate, threshold))
        if rate <= TEAM_BUDGET-1:
            if rate >= TEAM_BUDGET-4:
                break
    allowed = [row for row in tested if row[0] <= TEAM_BUDGET-1]
    if not allowed:
        raise RuntimeError("No budget-compliant development threshold")
    _, model.gate_threshold = max(allowed, key=lambda row: (row[0], -abs(row[1])))
    return measurements


def checkpoint_curve(root, model):
    curve = []
    info = read(root/"signaling_gate/config.json")["info"]
    probe = ListenerQ(info, "signaling_gate").eval()
    for path in sorted((root/"curve").glob("*.th"), key=lambda file: int(file.stem)):
        data = torch.load(path, map_location="cpu")
        probe.load_state_dict(data["agent"])
        probe.gate_threshold = model.gate_threshold
        rows = [episode(seed, probe) for seed in range(82_718_000, 82_718_008)]
        curve.append(dict(steps=data["steps"], bytes_per_team_step=sum(x["bytes"] for x in rows)/sum(x["steps"] for x in rows)))
    return curve


def init_workers(arms):
    global models
    models = arms


def paired(seed):
    rows = {a: episode(seed, m, trace=a == "signaling_gate") for a, m in models.items()}
    assert len({row["initial"] for row in rows.values()}) == 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    training, agents = {}, {}
    for arm in ARMS:
        folder = args.root/arm
        cfg, done = read(folder/"config.json"), read(folder/"done.json")
        assert cfg["seed"] == 17 and cfg["kind"] == "ls" and done["steps"] == 2_005_000
        path = folder/"checkpoint.th"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == done["sha256"]
        model = ListenerQ(cfg["info"], arm).eval()
        model.load_state_dict(torch.load(path, map_location="cpu")["agent"])
        agents[arm] = model
        training[arm] = done
    calibration = set_budget(agents["signaling_gate"])
    seeds = list(range(82_717_000, 82_717_128))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_workers, initargs=(agents,)) as pool:
        rows = list(pool.map(paired, seeds))
    out = args.root/"evaluation"
    out.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        write(out/f"{i:03}.json", row)
    metrics = {}
    for arm in ARMS:
        d = [row[arm] for row in rows]
        metrics[arm] = dict(n=len(d), wins=sum(x["won"] for x in d), matched=sum(x["matched"] for x in d),
                            mean_return=float(np.mean([x["score"] for x in d])),
                            bytes_per_team_step=sum(x["bytes"] for x in d)/sum(x["steps"] for x in d))
    swaps = {}
    for group in ("far", "near"):
        cases = [row["signaling_gate"]["swaps"][group] for row in rows if group in row["signaling_gate"]["swaps"]]
        swaps[group] = dict(cases=len(cases),
                            actions_changed=sum(c["matched"]["action"] != c["distractor"]["action"] for c in cases),
                            mean_return_delta_5=float(np.mean([c["matched"]["return_first_five"]
                                                              -c["distractor"]["return_first_five"] for c in cases])) if cases else None)
    write(out/"result.json", dict(arms=metrics, train=training, calibration=calibration, seeds=seeds,
                                 threshold=agents["signaling_gate"].gate_threshold,
                                 bandwidth_curve=checkpoint_curve(args.root, agents["signaling_gate"]),
                                 routing_intervention=swaps))


if __name__ == "__main__":
    main()
