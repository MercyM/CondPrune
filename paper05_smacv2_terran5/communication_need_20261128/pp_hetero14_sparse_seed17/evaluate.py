"""Evaluate the two scratch-trained arms on paired, locked starts."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

from baselines import RecurrentQ, greedy
from predator_prey import HeterogeneousPredatorPrey, PredatorPrey
from train import configure_imports, read, write


def fingerprint(env):
    return hashlib.sha256(np.asarray(env.get_state(), dtype="<f4").tobytes()).hexdigest()


def locked_reset(env, kind, world):
    if kind == "pp":
        env.reset(seed=world["seed"])
    else:
        reset = copy.deepcopy(world["reset_config"])
        for key in ("ally_start_positions", "enemy_start_positions"):
            reset[key]["item"] = np.asarray(reset[key]["item"])
        env.env.reset(reset)
    return fingerprint(env)


@torch.no_grad()
def episode(env, kind, world, agent):
    initial = locked_reset(env, kind, world)
    last = torch.zeros(1, 1, agent.n, agent.actions)
    memory, score, sent = None, 0., 0
    for step in range(env.get_env_info()["episode_limit"]):
        obs = torch.as_tensor(np.asarray(env.get_obs()), dtype=torch.float32)[None, None]
        legal = torch.as_tensor(np.asarray(env.get_avail_actions()), dtype=torch.bool)[None, None]
        q, memory, packets = agent(obs, last, legal, memory)
        actions = greedy(q, legal)
        sent += int(packets.item())
        reward, done, info = env.step(actions[0, 0].tolist())
        score += float(reward)
        if done:
            result = dict(initial=initial, won=bool(info["battle_won"]), score=score, steps=step+1,
                          bytes=sent * agent.packet_size * 4)
            if kind == "pp":
                result["captured"] = info["captured"]
            return result
        last.zero_().scatter_(-1, actions.unsqueeze(-1), 1)
    raise RuntimeError("Episode failed to end by the environment step cap")


def paired_game(kind, world, configs, models, out):
    dest = out / f'{world["index"]:03}.json'
    if dest.exists():
        return read(dest)
    result = dict(index=world["index"])
    if kind == "fog":
        from pysc2.lib.remote_controller import ConnectError
        from terran import make_env
    for arm in ("zero", "full"):
        if kind == "pp":
            factory = HeterogeneousPredatorPrey if configs[arm].get("heterogeneous") else PredatorPrey
            env = factory(**configs[arm]["env_args"])
            result[arm] = episode(env, kind, world, models[arm])
        else:
            assert world["sc2_seed"] % 1000 == 0
            for attempt in range(3):
                env = make_env(**dict(configs[arm]["env_args"], seed=world["sc2_seed"] // 1000,
                                      worker_seed_offset=False))
                try:
                    result[arm] = episode(env, kind, world, models[arm])
                    break
                except ConnectError:
                    if attempt == 2:
                        raise
                finally:
                    env.close()
    if result["zero"]["initial"] != result["full"]["initial"]:
        raise RuntimeError(f'Scenario {world["index"]} began in different states')
    write(dest, result)
    return result


def summarize(rows, kind, trains, prey_count=PredatorPrey.n_prey):
    metrics = {}
    for arm in ("zero", "full"):
        data = [row[arm] for row in rows]
        counts = len(data)
        won = sum(r["won"] for r in data)
        metrics[arm] = dict(games=counts, won=won, win_rate=won / counts,
                            mean_return=float(np.mean([r["score"] for r in data])),
                            bytes_per_team_step=sum(r["bytes"] for r in data) / sum(r["steps"] for r in data),
                            training_steps=trains[arm]["steps"])
        if kind == "pp":
            metrics[arm]["prey_caught"] = sum(r["captured"] for r in data)
            metrics[arm]["capture_fraction"] = metrics[arm]["prey_caught"] / (counts * prey_count)
    full, zero = metrics["full"], metrics["zero"]
    diff = full["mean_return"] - zero["mean_return"]
    win_diff = full["win_rate"] - zero["win_rate"]
    relative_gain = diff / zero["mean_return"] if zero["mean_return"] > 0 else None
    # Relative improvement is interpretable only from a strictly positive base.
    qualifies = relative_gain >= .5 if kind == "pp" and relative_gain is not None else (
        win_diff >= .15 if kind == "fog" else None)
    return dict(kind=kind, arms=metrics, mean_return_delta=diff, win_rate_delta=win_diff,
                relative_return_gain=relative_gain, qualified=qualifies,
                full_only_wins=sum(r["full"]["won"] and not r["zero"]["won"] for r in rows),
                zero_only_wins=sum(r["zero"]["won"] and not r["full"]["won"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pp", "fog"))
    parser.add_argument("sms", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    configure_imports(args.sms)
    if args.kind == "fog":
        from absl import flags
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["communication-need-evaluation"])
    torch.set_num_threads(1)
    out = args.root / f"{args.kind}-eval"
    out.mkdir(exist_ok=True)
    configs, models, trains = {}, {}, {}
    for arm in ("zero", "full"):
        folder = args.root / f"{args.kind}-{arm}"
        trains[arm] = read(folder / "done.json")
        configs[arm] = read(folder / "config.json")
        path = folder / "checkpoint.th"
        if hashlib.sha256(path.read_bytes()).hexdigest() != trains[arm]["sha256"]:
            raise RuntimeError(f"Checkpoint digest mismatch for {folder}")
        saved = torch.load(path, map_location="cpu")
        if saved["steps"] < configs[arm]["budget"] or saved["steps"] != trains[arm]["steps"]:
            raise RuntimeError(f"Incomplete training at {folder}")
        model = RecurrentQ(configs[arm]["info"], arm == "full", args.kind == "fog")
        model.load_state_dict(saved["agent"])
        models[arm] = model.eval()

    if args.kind == "pp":
        worlds = [dict(index=i, seed=82517000+i) for i in range(128)]
    else:
        manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        if manifest_hash != "5fb3844d651b3678958b11dc054d1039de099ce27d15cb0cebd0ef71835c9b85":
            raise ValueError("Expected the previous locked 256-start Terran manifest")
        worlds = read(args.manifest)["scenarios"]
        assert len(worlds) == 256 and len({w["index"] for w in worlds}) == 256
    inputs = dict(worlds=worlds, trains=trains)
    input_path = out / "inputs.json"
    if input_path.exists() and read(input_path) != inputs:
        raise RuntimeError(f"Pair cache at {out} belongs to different inputs")
    write(input_path, inputs)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(paired_game, args.kind, w, configs, models, out) for w in worlds]
        rows = [job.result() for job in jobs]
    write(out / "result.json", summarize(rows, args.kind, trains, configs["full"]["info"].get("prey_count", 4)))


if __name__ == "__main__":
    main()
