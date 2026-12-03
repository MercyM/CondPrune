"""Train a single communication arm from random initialization."""

import argparse
from collections import deque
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
from predator_prey import HeterogeneousPredatorPrey, PredatorPrey
from pp_routing import GATED_ARMS, PRUNE_ARM, PRUNE_BUDGET, SIGNAL_BYTES, WARM_ARMS, RoutedController, RoutedLearner, RoutedQ
from pp_external import ARMS as EXTERNAL_ARMS, ExternalLearner, ExternalQ


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def environment(kind, seed, env_config, heterogeneous=False, grid_size=10, miss_penalty=.5,
                prey_count=4, episode_limit=50):
    if kind == "pp":
        factory = HeterogeneousPredatorPrey if heterogeneous else PredatorPrey
        return factory, dict(seed=seed, grid_size=grid_size, miss_penalty=miss_penalty,
                             prey_count=prey_count, episode_limit=episode_limit)
    from terran import make_env
    return make_env, dict(read(env_config)["env_args"], seed=seed, sight_fraction=.35)


def configure_imports(sms):
    sys.path.insert(0, str(Path(sms).resolve() / "src"))
    nearby = Path(__file__).resolve().parent.parent / "smacv2"
    if nearby.is_dir():
        sys.path.append(str(nearby))


def apply_capture_curriculum(batch, count, predators, prey):
    """Use capture-only rewards for the first count valid transitions of this batch."""
    filled = batch["filled"][..., 0].bool()
    valid = (filled[:, :-1] & filled[:, 1:]).T
    early = valid & (valid.flatten().cumsum(0).view_as(valid) <= count)
    first = 2*predators
    present = batch["state"][..., first:first+2*prey:2] >= 0
    captured = (present[:, :-1] & ~present[:, 1:]).sum(-1)
    reward = batch["reward"][:, :-1, 0]
    reward[early.T] = 10.*captured[early.T].to(reward.dtype)
    return int(early.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pp", "fog", "ls"))
    parser.add_argument("arm", choices=("zero", "full", *WARM_ARMS, "signaling_gate", PRUNE_ARM, *EXTERNAL_ARMS))
    parser.add_argument("sms", type=Path)
    parser.add_argument("env_config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--scope", choices=("visible", "global"), default="visible")
    parser.add_argument("--screen-decision", type=Path)
    parser.add_argument("--warm-fullcomm", type=Path)
    parser.add_argument("--heterogeneous", action="store_true")
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--miss-penalty", type=float, default=.5)
    parser.add_argument("--prey-count", type=int, default=4)
    parser.add_argument("--episode-limit", type=int, default=50)
    parser.add_argument("--t2-source", type=Path)
    parser.add_argument("--capture-curriculum", type=int, default=0)
    cfg = parser.parse_args()
    listener = cfg.kind == "ls"
    if cfg.grid_size < 4 or cfg.miss_penalty < 0:
        parser.error("The grid needs at least 4 cells per side and a nonnegative penalty")
    if not 1 <= cfg.prey_count <= cfg.grid_size ** 2 - 6 or cfg.episode_limit < 1:
        parser.error("Invalid prey count or episode limit")
    external = cfg.arm in EXTERNAL_ARMS
    routed = listener or cfg.arm in (*WARM_ARMS, "signaling_gate", PRUNE_ARM, *EXTERNAL_ARMS)
    warm = cfg.warm_fullcomm is not None
    if cfg.capture_curriculum and not (cfg.kind == "pp" and cfg.arm == "full" and not warm
                                       and not cfg.heterogeneous and cfg.miss_penalty == .5
                                       and 0 < cfg.capture_curriculum < (cfg.steps or 500_000)):
        parser.error("The capture curriculum is supported for the standard scratch FullComm PP backbone")
    if not listener and (routed or cfg.heterogeneous) and cfg.kind != "pp":
        parser.error("The three routing arms are defined for Predator–Prey")
    if cfg.screen_decision and (not routed or (cfg.steps or 500_000) <= 250_000):
        parser.error("Midpoint screening requires a routed run above 250,000 steps")
    if warm and (cfg.kind != "pp" or (not routed and cfg.arm != "full") or cfg.scope != "global" or cfg.screen_decision):
        parser.error("FullComm warm-start requires a global routing arm without midpoint screening")
    if cfg.arm == "fixed1" and not warm:
        parser.error("Fixed-1 belongs to the warm-start comparison")
    if cfg.arm in ("signaling_gate", PRUNE_ARM) and not (listener or warm):
        parser.error("Predator–Prey gating needs a compatible FullComm warm-start")
    if external and (not warm or (cfg.arm == "t2mac" and cfg.t2_source is None)):
        parser.error("External Predator–Prey arms require the matched warm-start and T2MAC source if applicable")
    configure_imports(cfg.sms)
    from absl import flags
    from components.episode_buffer import ReplayBuffer
    from envs import REGISTRY
    from modules.mixers.qmix import QMixer
    from runners.parallel_runner import ParallelRunner
    from utils.logging import Logger, get_logger
    if listener:
        from listener_baselines import ARMS as LS_ARMS, ListenerController, ListenerLearner, ListenerQ, ListenerSpeaker
        if cfg.arm not in LS_ARMS:
            parser.error("Unknown Listener–Speaker arm")
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["communication-need"])

    torch.set_num_threads(1)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    budget = cfg.steps or {"pp": 500_000, "fog": 1_000_000, "ls": 2_005_000}[cfg.kind]
    workers = cfg.workers or (12 if cfg.kind == "fog" else 8)
    anneal = 150_000 if cfg.kind == "pp" else 500_000
    if listener:
        factory, env_args = ListenerSpeaker, dict(seed=cfg.seed)
    else:
        factory, env_args = environment(cfg.kind, cfg.seed, cfg.env_config, cfg.heterogeneous,
                                        cfg.grid_size, cfg.miss_penalty, cfg.prey_count, cfg.episode_limit)
    REGISTRY["communication_need"] = factory
    cfg.out.mkdir(parents=True, exist_ok=False)
    opts = SimpleNamespace(env="communication_need", mac="basic", env_args=env_args,
                           batch_size_run=workers, test_nepisode=workers, runner_log_interval=10000,
                           device="cpu", pre_transition_items=["state", "avail_actions", "obs"],
                           post_transition_items=["reward", "terminated"])
    if listener:
        opts.pre_transition_items.append("msg")

    class TrackedRunner(ParallelRunner):
        def _log(self, returns, stats, prefix):
            record = dict(steps=self.t_env, episodes=len(returns), win_rate=stats.get("battle_won", 0) / len(returns),
                          score=float(np.mean(returns)), epsilon=self.mac.action_selector.epsilon)
            if "captured" in stats:
                record["prey_per_episode"] = stats["captured"] / len(returns)
            if cfg.capture_curriculum:
                record["score_basis"] = "standard_penalty_for_comparable_logging"
            if "matched" in stats:
                record["correct_listener_matches_per_episode"] = stats["matched"] / len(returns)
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
            width = n if listener else n - 1
            scheme["route"] = {"vshape": width, "group": "agents", "dtype": torch.bool}
            scheme["route_noise"] = {"vshape": width, "group": "agents"}
        if listener:
            scheme["msg"] = {"vshape": 2*n, "group": "agents"}
        groups = {"agents": n}
        replay = ReplayBuffer(scheme, groups, 1024, info["episode_limit"] + 1, device="cpu")
        if listener:
            agent = ListenerQ(info, cfg.arm)
        elif external:
            agent = ExternalQ(info, cfg.arm, cfg.t2_source)
        elif routed:
            agent = RoutedQ(info, cfg.arm, cfg.scope, gate_bias=2. if warm else .5)
        else:
            agent = RecurrentQ(info, cfg.arm == "full", cfg.kind == "fog")
        mixer = QMixer(SimpleNamespace(n_agents=n, state_shape=info["state_shape"], mixing_embed_dim=32,
                                      hypernet_layers=2, hypernet_embed=64))
        source = None
        if warm:
            source = read(cfg.warm_fullcomm / "done.json")
            source_config = read(cfg.warm_fullcomm / "config.json")
            checkpoint = cfg.warm_fullcomm / "checkpoint.th"
            if (source_config["kind"], source_config["arm"], source_config["seed"], source_config["info"]) != (
                    "pp", "full", cfg.seed, info):
                raise ValueError("Expected the matching Predator–Prey FullComm checkpoint")
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError("FullComm checkpoint digest mismatch")
            weights = torch.load(checkpoint, map_location="cpu")
            source_budget = source_config["budget"]
            if not source_budget <= weights["steps"] == source["steps"] < source_budget + 400:
                raise ValueError("Expected the final FullComm weights for the recorded training budget")
            missing, unexpected = agent.load_state_dict(weights["agent"], strict=False)
            expected = {key for key in agent.state_dict() if key.startswith(("router.", "signal_head."))}
            if set(missing) != expected or unexpected:
                raise ValueError("FullComm backbone does not match")
            mixer.load_state_dict(weights["mixer"], strict=True)
        if listener:
            learner, controller = ListenerLearner(agent, mixer), ListenerController(agent)
        elif external:
            learner, controller = ExternalLearner(agent, mixer), RoutedController(agent, anneal, warm)
        else:
            learner = RoutedLearner(agent, mixer, warm) if routed else Learner(agent, mixer)
            controller = RoutedController(agent, anneal, warm) if routed else Controller(agent, anneal, warm)
        runner.setup(scheme, groups, {}, controller)
        protocol = dict(kind=cfg.kind, arm=cfg.arm, seed=cfg.seed, budget=budget, anneal=anneal, scope=cfg.scope,
                        workers=workers, batch_size=32, info=info, env_args=env_args, warm_source=source,
                        warm_epsilon=.05 if warm else None, heterogeneous=cfg.heterogeneous,
                        t2_source=str(cfg.t2_source) if cfg.t2_source else None)
        if cfg.capture_curriculum:
            protocol["capture_curriculum"] = dict(no_miss_penalty_steps=cfg.capture_curriculum,
                                                  standard_miss_penalty=cfg.miss_penalty,
                                                  transition_order="time_then_worker")
        if cfg.arm == PRUNE_ARM:
            protocol["team_step_budget"] = PRUNE_BUDGET
        write(cfg.out / "config.json", protocol)
        milestone = 100_000
        physical_steps = 0
        warm_reward_steps = 0
        traffic_window = deque(maxlen=25)
        limit = 250_000 if cfg.screen_decision else budget
        while runner.t_env < budget:
            before = runner.t_env
            batch = runner.run()
            physical_steps += runner.t_env - before
            if before < cfg.capture_curriculum:
                warm_reward_steps += apply_capture_curriculum(batch, cfg.capture_curriculum-before, n, cfg.prey_count)
                if runner.t_env >= cfg.capture_curriculum:
                    assert warm_reward_steps == cfg.capture_curriculum
                    write(cfg.out/"curriculum_transition.json", dict(capture_only_transitions=warm_reward_steps,
                                                                  end_of_transition_batch=runner.t_env))
            if (routed or warm or cfg.heterogeneous) and runner.t_env > limit:
                # Keep exactly the requested transitions in replay. Retain their
                # next-state frame for TD bootstrap, masking unused suffixes.
                filled = batch["filled"][..., 0]
                actual = (filled[:, :-1].bool() & filled[:, 1:].bool()).T
                accepted = actual & (actual.flatten().cumsum(0).view_as(actual) <= limit - before)
                filled[:, 1:] *= accepted.T
                runner.t_env = limit
            replay.insert_episode_batch(batch)
            if warm and cfg.arm in GATED_ARMS:
                valid = batch["filled"][:, :-1].bool() & batch["filled"][:, 1:].bool()
                packets = int((batch["route"][:, :-1] & valid.unsqueeze(-1)).sum())
                traffic_window.append((packets, int(valid.sum())))
                if before < 200_000 <= runner.t_env:
                    measured = 32 * sum(p for p, _ in traffic_window) / sum(t for _, t in traffic_window)
                    if cfg.arm == "signaling_gate":
                        measured += SIGNAL_BYTES
                    limit_bytes = PRUNE_BUDGET+16 if cfg.arm == PRUNE_ARM else 400.
                    if measured > limit_bytes:
                        learner.budget_multiplier = 1.25
                    write(cfg.out / "budget_at_200k.json", dict(training_rollout_bytes=measured,
                                                                budget_weight=learner.budget_multiplier))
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
                if external:
                    write(cfg.out / "router_audit.json", learner.audit())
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
