"""Evaluate the two matched PP communication adapters on the original starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

from baselines import greedy
from evaluate import fingerprint
from pp_external import ARMS, BYTES, ExternalQ
from predator_prey import PredatorPrey
from train import read, write


MODELS = {}


def load_models(root, t2_source=None):
    torch.set_num_threads(1)
    for arm in ARMS:
        folder = root / arm
        config = read(folder / "config.json")
        checkpoint = folder / "checkpoint.th"
        finished = read(folder / "done.json")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != finished["sha256"]:
            raise ValueError(f"Checkpoint changed for {arm}")
        data = torch.load(checkpoint, map_location="cpu")
        if data["steps"] != config["budget"] or config["budget"] != 300000:
            raise ValueError(f"Incomplete adaptation for {arm}")
        model = ExternalQ(config["info"], arm, t2_source or config["t2_source"])
        model.load_state_dict(data["agent"])
        MODELS[arm] = model.eval(), config["env_args"]


@torch.no_grad()
def run_world(index, seed=None):
    rows = {}
    if seed is None:
        seed = 82517000 + index
    for arm, (agent, params) in MODELS.items():
        env = PredatorPrey(**params)
        env.reset(seed=seed)
        initial = fingerprint(env)
        previous = torch.zeros(1, 1, agent.n, agent.actions)
        memory, reward, total_bytes = None, 0., 0
        header, packet = BYTES[arm]
        for step in range(params["episode_limit"]):
            obs = torch.as_tensor(np.asarray(env.get_obs()), dtype=torch.float32)[None, None]
            legal = torch.as_tensor(np.asarray(env.get_avail_actions()), dtype=torch.bool)[None, None]
            hidden, memory, payload, _, _, _, _, route, _ = agent.routed(obs, previous, legal, memory=memory)
            actions = greedy(agent.q(hidden, payload, route), legal)
            sent = header + int(route.sum())*packet
            assert sent <= 384
            total_bytes += sent
            score, done, info = env.step(actions[0, 0].tolist())
            reward += score
            previous.zero_().scatter_(-1, actions.unsqueeze(-1), 1)
            if done:
                rows[arm] = dict(initial=initial, won=bool(info["battle_won"]), score=reward,
                                 captured=info["captured"], bytes=total_bytes, steps=step+1)
                break
        else:
            raise RuntimeError("Episode exceeded horizon")
    assert rows[ARMS[0]]["initial"] == rows[ARMS[1]]["initial"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_models, initargs=(root,)) as pool:
        rows = list(pool.map(run_world, range(128)))
    out = root / "external"
    out.mkdir(exist_ok=True)
    scores = {}
    for index, record in enumerate(rows):
        write(out / f"{index:03}.json", record)
    for arm in ARMS:
        data = [row[arm] for row in rows]
        scores[arm] = dict(games=len(data), won=sum(row["won"] for row in data),
                           prey_caught=sum(row["captured"] for row in data),
                           mean_return=float(np.mean([row["score"] for row in data])),
                           bytes_per_team_step=sum(row["bytes"] for row in data)/sum(row["steps"] for row in data),
                           checkpoint=read(root/arm/"done.json"),
                           router_audit=read(root/arm/"router_audit.json"))
    write(out / "result.json", scores)


if __name__ == "__main__":
    main()
