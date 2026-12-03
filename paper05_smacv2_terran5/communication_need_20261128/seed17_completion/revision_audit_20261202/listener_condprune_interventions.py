"""Replay one extra unrelated coordinate at every frozen CondPrune decision."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from listener_baselines import ListenerSpeaker
from listener_signal_audit import batch_at, decision, model, snapshot
from native_listener_dop import locked_episode
from train import read, write


SEEDS = (17, 29, 43)
MOVES = np.asarray([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])


def frozen_actions(mac, steps, frame, side, world_seed):
    """Tabulate the native actor for each cell and each shared random draw."""
    cells = np.indices((side, side)).reshape(2, -1).T
    speakers = np.asarray(frame["speakers"])
    count = speakers.shape[0]
    destinations = cells[:, None] + MOVES
    legal = ((0 <= destinations) & (destinations < side)).all(-1)
    dest = np.clip(destinations, 0, side - 1)
    next_cell = dest[..., 0] * side + dest[..., 1]
    obs = torch.eye(count).expand(len(cells), 1, count, count)
    legal_tensor = torch.from_numpy(legal[:, None, None]).expand(-1, 1, count, -1)
    displacements = torch.from_numpy((speakers[None] - cells[:, None]).astype(np.float32))
    packets = displacements[:, None, None].expand(-1, 1, count, -1, -1)
    routes = mac.route(obs, legal_tensor, packets, steps, False)
    listeners = torch.arange(count)
    scenarios = [routes]
    for offset in range(1, count):
        route = routes.clone()
        route[..., listeners, (listeners + offset) % count] = 1.
        scenarios.append(route)
    logits = torch.stack([mac.actor_logits(obs, legal_tensor, packets, m)[:, 0] for m in scenarios])
    horizon = frame["horizon"]
    rng = torch.Generator().manual_seed(world_seed + 8817)
    noise = torch.stack([
        -torch.log(-torch.log(torch.rand((1, count, len(MOVES)), generator=rng) + 1e-20))
        for _ in range(horizon)
    ])
    actions = (logits[:, None] + noise[None]).argmax(-1).numpy()
    scores = -.01 * np.linalg.norm(cells[:, None] - speakers[None], axis=-1)
    route_map = routes[:, 0].numpy()
    return cells, next_cell, scores, actions, logits.softmax(-1).numpy(), route_map


def evaluate_world(mac, steps, world_seed, archived):
    env = ListenerSpeaker(17)
    env.reset(world_seed)
    frame = snapshot(env)
    horizon = env.env._max_episode_steps
    side = env.env.rows
    assert side == env.env.cols
    frame["horizon"] = horizon
    checksum = hashlib.sha256(np.asarray(frame["listeners"]+frame["speakers"], dtype="<i4").tobytes()).hexdigest()
    assert checksum == archived["initial"]
    cells, next_cell, rewards, actions, probabilities, route_map = frozen_actions(mac, steps, frame, side, world_seed)
    n = env.env.n_agents
    listeners = np.arange(n)
    positions = np.asarray(frame["listeners"])
    live = positions[:, 0] * side + positions[:, 1]
    score = 0.
    counts = 0
    changed = 0
    effects = []
    example = None
    baseline_actions = actions[0]
    # Since listeners do not collide and the actor is feed-forward, this
    # backward rollout equals explicit replay for every single-listener branch.
    future = np.zeros((horizon+1, len(cells), n))
    for step in range(horizon-1, -1, -1):
        destination = next_cell[np.arange(len(cells))[:, None], baseline_actions[step]]
        future[step] = rewards[destination, listeners] + future[step+1, destination, listeners]
    for step in range(horizon):
        actual = baseline_actions[step, live, listeners]
        route = route_map[live, listeners]
        if not np.array_equal(route, np.eye(n)):
            raise ValueError("Expected one matched coordinate per listener on the original trajectory")
        original = next_cell[live, actual]
        reference = rewards[original, listeners] + future[step+1, original, listeners]
        for offset in range(1, n):
            amended = actions[offset, step, live, listeners]
            alternative = next_cell[live, amended]
            delta = rewards[alternative, listeners] + future[step+1, alternative, listeners] - reference
            counts += n
            changed += int((actual != amended).sum())
            effects.extend(map(float, delta))
            if example is None:
                arrivals = np.all(cells[original] == np.asarray(frame["speakers"]), axis=-1)
                new_arrival = arrivals & (original != live) & (actual != amended)
                if new_arrival.any():
                    i = int(np.flatnonzero(new_arrival)[0])
                    example = dict(world_seed=world_seed, step=step+1, listener=i, extra_speaker=(i+offset)%n,
                                   listeners=cells[live].tolist(), speakers=frame["speakers"],
                                   action=int(actual[i]), action_with_extra=int(amended[i]),
                                   probabilities=probabilities[0, live[i], i].tolist(),
                                   probabilities_with_extra=probabilities[offset, live[i], i].tolist(),
                                   next_position=cells[original[i]].tolist(),
                                   next_position_with_extra=cells[alternative[i]].tolist(),
                                   delta_team_return=float(delta[i]))
        received, done, info = env.step(actual.tolist())
        score += received
        if not np.array_equal(cells[original], np.asarray(snapshot(env)["listeners"])):
            raise ValueError("Tabulated transition diverged from the native environment")
        live = original
        assert done == (step == horizon-1)
    assert abs(score - archived["score"]) < 1e-7
    assert abs(score - future[0, positions[:, 0] * side + positions[:, 1], listeners].sum()) < 1e-7
    assert archived["matched"] == info["matched"] and archived["bytes"] == 8*n*horizon
    return dict(initial=checksum, team_steps=horizon, listener_decisions=horizon*n, interventions=counts,
                action_changes=changed, return_delta_sum=sum(effects), baseline_return=score, example=example)


def verify_branch(mac, steps, example, baseline_return):
    env = ListenerSpeaker(17)
    env.reset(example["world_seed"])
    torch.manual_seed(example["world_seed"] + 8817)
    score = 0.
    for step in range(1, env.env._max_episode_steps+1):
        route = None
        if step == example["step"]:
            assert snapshot(env)["listeners"] == example["listeners"]
            obs, legal, packets = mac.inputs(batch_at(env), slice(None))
            route = mac.route(obs, legal, packets, steps, False)
            route[0, 0, example["listener"], example["extra_speaker"]] = 1.
        row, _ = decision(mac, steps, env, forced_route=route)
        if route is not None:
            assert row["actions"][example["listener"]] == example["action_with_extra"]
        reward, _, _ = env.step(row["actions"])
        score += reward
    assert abs(score - baseline_return - example["delta_team_return"]) < 1e-7


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.checkout/"src"), str(args.checkout/"listener_speaker")]
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seed in SEEDS:
        reference = args.reference / f"ls-{seed}"
        record = read(reference/"paired/result.json")["condprune"]
        archived = read(reference/"paired/condprune.json")
        mac, steps = model(reference, "condprune", record["calibration"]["threshold"])
        assert len(archived) == 128
        replay = locked_episode(mac, 82_717_000, steps)
        assert abs(replay["score"] - archived[0]["score"]) < 1e-7
        rows = [evaluate_world(mac, steps, 82_717_000+i, row) for i, row in enumerate(archived)]
        first_example = next((r for r in rows if r["example"] is not None), None)
        if first_example is not None:
            verify_branch(mac, steps, first_example["example"], first_example["baseline_return"])
        write(args.output / f"seed{seed}.json", rows)
        counts = {key: sum(r[key] for r in rows) for key in ("team_steps", "listener_decisions",
                                                           "interventions", "action_changes")}
        summaries.append(dict(seed=seed, **counts,
                              action_change_rate=counts["action_changes"]/counts["interventions"],
                              original_mean_return=sum(r["baseline_return"] for r in rows)/len(rows),
                              mean_return_delta=sum(r["return_delta_sum"] for r in rows)/counts["interventions"]))
        print(summaries[-1], flush=True)
    with (args.output/"intervention_per_seed.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
