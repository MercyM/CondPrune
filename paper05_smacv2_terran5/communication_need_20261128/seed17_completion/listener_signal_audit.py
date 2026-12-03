"""Replay the frozen native DOP policies with signal interventions and frame capture."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from listener_baselines import ListenerSpeaker
from native_listener_dop import StepBatch, locked_episode
from native_listener_sparse import cost, register
from train import read, write


def model(root, arm, threshold=0.):
    from controllers import REGISTRY
    from types import SimpleNamespace
    register(arm)
    check = read(root/arm/"done.json")
    config = read(root/arm/"config.json")
    assert hashlib.sha256((root/arm/"agent.th").read_bytes()).hexdigest() == check["sha256"]
    args = SimpleNamespace(**dict(config, n_agents=4, n_actions=5, state_shape=8,
                                  device="cpu", use_cuda=False))
    mac = REGISTRY["sms_mac"]({"obs": {"vshape": 4}}, {"agents": 4}, args)
    mac.load_models(str(root/arm))
    mac.agent.eval()
    mac.gate_threshold = threshold
    return mac, check["steps"]


def signal_control(mac, mode, seed):
    original = mac.signal_values
    rng = np.random.default_rng(seed + 62_017)

    def signal(packets):
        raw = original(packets)
        if mode == "zero":
            return torch.zeros_like(raw)
        return raw[..., rng.permutation(mac.n_agents)]

    return signal


def batch_at(env):
    return StepBatch(obs=torch.from_numpy(env.get_obs())[None, None],
                     msg=torch.from_numpy(env.get_msg())[None, None],
                     avail_actions=torch.from_numpy(env.get_avail_actions())[None, None])


def snapshot(env):
    return dict(listeners=[list(map(int, p.position)) for p in env.env.players],
                speakers=[list(map(int, s.position)) for s in env.env.speakers])


def decision(mac, steps, env, noise_seed=None, forced_route=None):
    obs, legal, packets = mac.inputs(batch_at(env), slice(None))
    route = mac.route(obs, legal, packets, steps, False) if forced_route is None else forced_route
    masked = mac.actor_logits(obs, legal, packets, route)
    if noise_seed is not None:
        torch.manual_seed(noise_seed)
    actions = mac.action_selector.select_action(masked[:, 0], legal[:, 0], steps, test_mode=True)[0]
    raw = mac.agent.policy(torch.cat((obs, (packets*route.unsqueeze(-1)).flatten(-2)), -1))
    row = dict(actions=actions.tolist(), policy=masked.softmax(-1)[0, 0].tolist(),
               action_logits=raw[0, 0].tolist(), legal=legal[0, 0].tolist(),
               edges=route[0, 0].bool().tolist())
    if hasattr(mac.agent, "signal_head"):
        row["signal"] = mac.signal_values(packets)[0, 0].tolist()
    return row, route


def arrivals(frame):
    return [i for i, (x, y) in enumerate(zip(frame["listeners"], frame["speakers"])) if x == y]


def five_steps(mac, steps, start, seed, first=None, first_rng=None):
    env = deepcopy(start)
    trajectory = [snapshot(env)["listeners"]]
    actions = []
    for offset in range(5):
        if offset == 0 and first_rng is not None:
            torch.random.set_rng_state(first_rng)
        row, _ = decision(mac, steps, env, seed+offset if offset or first_rng is None else None,
                          forced_route=first if offset == 0 else None)
        _, done, _ = env.step(row["actions"])
        trajectory.append(snapshot(env)["listeners"])
        actions.append(row["actions"])
        if done:
            break
    return dict(trajectory=trajectory, actions=actions)


def trace(mac, steps, sms, sms_steps, seed, next_example):
    env = ListenerSpeaker(17)
    env.reset(seed)
    torch.manual_seed(seed+8817)
    frames = []
    for t in range(50):
        state = snapshot(env)
        before = deepcopy(env) if next_example[0] is None and t <= 45 else None
        original_rng = torch.random.get_rng_state() if before is not None else None
        signal, _ = decision(mac, steps, env)
        _, done, _ = env.step(signal["actions"])
        after = snapshot(env)
        frames.append(dict(step=t, **state, **signal, arrived=arrivals(after), post=after))
        if before is not None and set(arrivals(after)) - set(arrivals(state)):
            rng_state = torch.random.get_rng_state()
            noise = seed*100 + t
            torch.random.set_rng_state(original_rng)
            model_a, _ = decision(mac, steps, before)
            torch.random.set_rng_state(original_rng)
            model_b, sms_route = decision(sms, sms_steps, before)
            changed = [i for i, (a, b) in enumerate(zip(model_a["actions"], model_b["actions"])) if a != b]
            choices = [i for i in changed if i in set(arrivals(after))-set(arrivals(state)) and
                       sum(model_a["edges"][i]) == 1 and model_a["edges"][i][i] and
                       sum(model_b["edges"][i]) == 2 and model_b["edges"][i][i]]
            if choices:
                torch.random.set_rng_state(original_rng)
                fixed, _ = decision(mac, steps, before, forced_route=sms_route)
                next_example[0] = dict(seed=seed, step=t, listener=choices[0], **state,
                                       signaling_gate={**model_a, **five_steps(mac, steps, before, noise, first_rng=original_rng)},
                                       sms2={**model_b, **five_steps(sms, sms_steps, before, noise, first_rng=original_rng)},
                                       fixed_actor={**fixed, **five_steps(mac, steps, before, noise, sms_route, original_rng)})
            torch.random.set_rng_state(rng_state)
        if done:
            break
    return dict(seed=seed, frames=frames)


@torch.no_grad()
def audit(root, out, figures):
    reference = read(root/"paired/result.json")["signaling_gate"]
    mac, steps = model(root, "signaling_gate", reference["calibration"]["threshold"])
    original = mac.signal_values
    worlds = range(82_717_000, 82_717_128)
    all_rows, metrics = {}, {}
    for mode in ("original", "zero", "shuffle"):
        rows = []
        for seed in worlds:
            mac.signal_values = original if mode == "original" else signal_control(mac, mode, seed)
            rows.append(locked_episode(mac, seed, steps, count_paired_routes=True))
            mac.signal_values = original
        all_rows[mode] = rows
        metrics[mode] = dict(won=sum(r["won"] for r in rows), matched=sum(r["matched"] for r in rows),
                             mean_return=float(np.mean([r["score"] for r in rows])),
                             bytes_per_team_step=cost("signaling_gate", rows), games=len(rows),
                             paired_speaker_packets=sum(r["paired_speaker_packets"] for r in rows))
    previous = read(root/"paired/signaling_gate.json")
    if all_rows["original"] != previous:
        raise RuntimeError("Frozen original policy does not reproduce the seed's locked results")
    for rows in zip(*all_rows.values()):
        assert len({r["initial"] for r in rows}) == 1
    out.mkdir(parents=True, exist_ok=True)
    write(out/"result.json", metrics)
    for mode, rows in all_rows.items():
        write(out/f"{mode}.json", rows)
    if figures:
        sms, sms_steps = model(root, "sms2")
        example = [None]
        traces = [trace(mac, steps, sms, sms_steps, seed, example) for seed in worlds]
        write(out/"frames.json", traces)
        if example[0] is None:
            raise RuntimeError("No arrival frame with a different SMS action was found")
        write(out/"selected_pruning_frame.json", example[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frames", action="store_true")
    a = p.parse_args()
    sys.path[:0] = [str(a.checkout/"src"), str(a.checkout/"listener_speaker")]
    torch.set_num_threads(1)
    audit(a.root, a.out, a.frames)
