"""Train a single communication arm from random initialization."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from baselines import Controller, Learner, RecurrentQ
from predator_prey import PredatorPrey


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def environment(kind, seed, env_config):
    if kind == "pp":
        return PredatorPrey, dict(seed=seed)
    from terran import make_env
    return make_env, dict(read(env_config)["env_args"], seed=seed, sight_fraction=.35)


def configure_imports(sms):
    sys.path.insert(0, str(Path(sms).resolve() / "src"))
    nearby = Path(__file__).resolve().parent.parent / "smacv2"
    if nearby.is_dir():
        sys.path.append(str(nearby))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pp", "fog"))
    parser.add_argument("arm", choices=("zero", "full"))
    parser.add_argument("sms", type=Path)
    parser.add_argument("env_config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int, default=17)
    cfg = parser.parse_args()
    configure_imports(cfg.sms)
    from absl import flags
    from components.episode_buffer import ReplayBuffer
    from envs import REGISTRY
    from modules.mixers.qmix import QMixer
    from runners.parallel_runner import ParallelRunner
    from utils.logging import Logger, get_logger
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["communication-need"])

    torch.set_num_threads(1)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    budget = cfg.steps or (500_000 if cfg.kind == "pp" else 1_000_000)
    workers = cfg.workers or (8 if cfg.kind == "pp" else 12)
    anneal = 150_000 if cfg.kind == "pp" else 500_000
    factory, env_args = environment(cfg.kind, cfg.seed, cfg.env_config)
    REGISTRY["communication_need"] = factory
    cfg.out.mkdir(parents=True, exist_ok=False)
    opts = SimpleNamespace(env="communication_need", mac="basic", env_args=env_args,
                           batch_size_run=workers, test_nepisode=workers, runner_log_interval=10000,
                           device="cpu", pre_transition_items=["state", "avail_actions", "obs"],
                           post_transition_items=["reward", "terminated"])

    class TrackedRunner(ParallelRunner):
        def _log(self, returns, stats, prefix):
            record = dict(steps=self.t_env, episodes=len(returns), win_rate=stats.get("battle_won", 0) / len(returns),
                          score=float(np.mean(returns)), epsilon=self.mac.action_selector.epsilon)
            if "captured" in stats:
                record["prey_per_episode"] = stats["captured"] / len(returns)
            print(json.dumps(record), flush=True)
            super()._log(returns, stats, prefix)

    runner = TrackedRunner(opts, Logger(get_logger()))
    try:
        info = runner.get_env_info()
        n = info["n_agents"]
        scheme = {"state": {"vshape": info["state_shape"]},
                  "obs": {"vshape": info["obs_shape"], "group": "agents"},
                  "avail_actions": {"vshape": info["n_actions"], "group": "agents", "dtype": torch.bool},
                  "actions": {"vshape": 1, "group": "agents", "dtype": torch.long},
                  "reward": {"vshape": 1}, "terminated": {"vshape": 1, "dtype": torch.bool}}
        groups = {"agents": n}
        replay = ReplayBuffer(scheme, groups, 1024, info["episode_limit"] + 1, device="cpu")
        agent = RecurrentQ(info, cfg.arm == "full", cfg.kind == "fog")
        mixer = QMixer(SimpleNamespace(n_agents=n, state_shape=info["state_shape"], mixing_embed_dim=32,
                                      hypernet_layers=2, hypernet_embed=64))
        learner = Learner(agent, mixer)
        runner.setup(scheme, groups, {}, Controller(agent, anneal))
        protocol = dict(kind=cfg.kind, arm=cfg.arm, seed=cfg.seed, budget=budget, anneal=anneal,
                        workers=workers, batch_size=32, info=info, env_args=env_args)
        write(cfg.out / "config.json", protocol)
        milestone = 100_000
        while runner.t_env < budget:
            batch = runner.run()
            replay.insert_episode_batch(batch)
            if replay.can_sample(32):
                batch = replay.sample(32)
                loss = learner.update(batch[:, :int(batch.max_t_filled())])
                if not np.isfinite(loss):
                    raise RuntimeError(f"Non-finite Q loss at {runner.t_env}")
            if runner.t_env >= min(milestone, budget):
                path = cfg.out / "checkpoint.th"
                temp = path.with_suffix(".tmp")
                torch.save(dict(agent=agent.state_dict(), mixer=mixer.state_dict(),
                                steps=runner.t_env), temp)
                temp.replace(path)
                write(cfg.out / "progress.json", dict(steps=runner.t_env, updates=learner.updates,
                                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                milestone += 100_000
        write(cfg.out / "done.json", read(cfg.out / "progress.json"))
    finally:
        runner.close_env()
        for worker in runner.ps:
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
