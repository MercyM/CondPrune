"""Train a single communication arm from random initialization."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from baselines import Controller, Learner, RecurrentQ
from predator_prey import PredatorPrey
from pp_routing import ARMS, RoutedController, RoutedLearner, RoutedQ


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
    parser.add_argument("arm", choices=("zero", "full", *ARMS))
    parser.add_argument("sms", type=Path)
    parser.add_argument("env_config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--scope", choices=("visible", "global"), default="visible")
    parser.add_argument("--screen-decision", type=Path)
    cfg = parser.parse_args()
    routed = cfg.arm in ARMS
    if routed and cfg.kind != "pp":
        parser.error("The three routing arms are defined for Predator–Prey")
    if cfg.screen_decision and (not routed or (cfg.steps or 500_000) <= 250_000):
        parser.error("Midpoint screening requires a routed run above 250,000 steps")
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
        if routed:
            scheme["route"] = {"vshape": n - 1, "group": "agents", "dtype": torch.bool}
            scheme["route_noise"] = {"vshape": n - 1, "group": "agents"}
        groups = {"agents": n}
        replay = ReplayBuffer(scheme, groups, 1024, info["episode_limit"] + 1, device="cpu")
        agent = RoutedQ(info, cfg.arm, cfg.scope) if routed else RecurrentQ(info, cfg.arm == "full", cfg.kind == "fog")
        mixer = QMixer(SimpleNamespace(n_agents=n, state_shape=info["state_shape"], mixing_embed_dim=32,
                                      hypernet_layers=2, hypernet_embed=64))
        learner = RoutedLearner(agent, mixer) if routed else Learner(agent, mixer)
        controller = RoutedController(agent, anneal) if routed else Controller(agent, anneal)
        runner.setup(scheme, groups, {}, controller)
        protocol = dict(kind=cfg.kind, arm=cfg.arm, seed=cfg.seed, budget=budget, anneal=anneal, scope=cfg.scope,
                        workers=workers, batch_size=32, info=info, env_args=env_args)
        write(cfg.out / "config.json", protocol)
        milestone = 100_000
        physical_steps = 0
        limit = 250_000 if cfg.screen_decision else budget
        while runner.t_env < budget:
            before = runner.t_env
            batch = runner.run()
            physical_steps += runner.t_env - before
            if routed and runner.t_env > limit:
                # Keep exactly the requested transitions in replay. Retain their
                # next-state frame for TD bootstrap, masking unused suffixes.
                filled = batch["filled"][..., 0]
                actual = (filled[:, :-1].bool() & filled[:, 1:].bool()).T
                accepted = actual & (actual.flatten().cumsum(0).view_as(actual) <= limit - before)
                filled[:, 1:] *= accepted.T
                runner.t_env = limit
            replay.insert_episode_batch(batch)
            if replay.can_sample(32):
                batch = replay.sample(32)
                batch = batch[:, :int(batch.max_t_filled())]
                loss = learner.update(batch, runner.t_env) if routed else learner.update(batch)
                if not np.isfinite(loss):
                    raise RuntimeError(f"Non-finite Q loss at {runner.t_env}")
            if runner.t_env >= min(milestone, limit):
                path = cfg.out / "checkpoint.th"
                temp = path.with_suffix(".tmp")
                torch.save(dict(agent=agent.state_dict(), mixer=mixer.state_dict(),
                                steps=runner.t_env), temp)
                temp.replace(path)
                write(cfg.out / "progress.json", dict(steps=runner.t_env, simulated_steps=physical_steps,
                                                      updates=learner.updates,
                                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                if runner.t_env >= milestone:
                    milestone += 100_000
            if limit != budget and runner.t_env == limit:
                progress = read(cfg.out / "progress.json")
                write(cfg.out / "screen.json", progress)
                while not cfg.screen_decision.exists():
                    time.sleep(2)
                decision = read(cfg.screen_decision)
                if not decision["continue"]:
                    write(cfg.out / "paused.json", progress)
                    return
                limit = budget
        write(cfg.out / "done.json", read(cfg.out / "progress.json"))
    finally:
        runner.close_env()
        for worker in runner.ps:
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
