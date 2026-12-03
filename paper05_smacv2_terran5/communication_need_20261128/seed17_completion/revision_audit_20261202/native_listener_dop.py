"""Run the author Listener–Speaker DOP trainer and evaluate locked starts."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import runpy
import inspect
import sys
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from listener_baselines import ListenerSpeaker
from train import read, write


FOLLOWUP_ARMS = ("native_varsms", "oracle1")


class EarlyCompletion(Exception):
    pass


class StepBatch(dict):
    batch_size = 1
    device = "cpu"


def native_config(checkout, arm, root, seed=17):
    assert arm in ("zero", "full", *FOLLOWUP_ARMS)
    config_dir = checkout/"src/config"
    cfg = {}
    algorithm = "sms" if arm == "native_varsms" else "fullcomm"
    for name in ("default", "envs/listener_speaker", f"algs/{algorithm}"):
        cfg.update(yaml.safe_load((config_dir/f"{name}.yaml").read_text()))
    # Explicit overrides from the author's run_ls_fullcomm.sh suite.
    cfg.update(seed=seed, name="fullcomm_ls", msg_dim=2, entropy_coef=0., device="cpu",
               use_cuda=False, use_tensorboard=False, unique_token=arm, local_results_path=str(root/arm))
    cfg["env_args"].update(seed=seed, key="listener_speaker:ListenerSpeaker-15x15-4-v1")
    if arm == "native_varsms":
        cfg.update(name="sms_ls", start_msg_select_timestep=200_000)
    elif arm == "oracle1":
        cfg["name"] = "oracle1_ls"
    return cfg


def native_env(**kwargs):
    env = ListenerSpeaker(kwargs["seed"], key=kwargs["key"].split(":")[-1])
    # The official outer wrapper reserves 100 steps in memory. The raw
    # registered 15x15-4 environment still ends at 50.
    get_info = env.get_env_info
    env.get_env_info = lambda: dict(get_info(), episode_limit=kwargs["time_limit"])
    return env


def register(arm):
    from envs import REGISTRY
    from modules.agents import REGISTRY as agents
    from modules.agents.sms_agent import SMSAgent
    REGISTRY["listener_speaker"] = native_env
    if arm in FOLLOWUP_ARMS:
        def compatible_env(**kwargs):
            env = native_env(**kwargs)
            legal = env.get_avail_actions
            env.get_avail_actions = lambda: legal().astype(np.int32)
            return env

        REGISTRY["listener_speaker"] = compatible_env
    if arm in ("zero", "oracle1"):
        class FixedRouteSMS(SMSAgent):
            def forward(self, inputs, batch, t_ep, hidden_state=None, dropout=False,
                        message_selector_on=False, msg_mask_agent=None, test_mode=False):
                n = self.args.n_agents
                route = inputs.new_zeros(inputs.size(0), n, n)
                if arm == "oracle1":
                    if inputs.shape[-1] != n:
                        raise ValueError("Oracle-1 requires the native one-hot paired-speaker observation")
                    route.scatter_(-1, inputs.argmax(-1, keepdim=True), 1)
                logits, hidden, _ = super().forward(inputs, batch, t_ep, hidden_state=hidden_state,
                                                    msg_mask_agent=route, test_mode=test_mode)
                return logits, hidden, route
        agents["sms"] = FixedRouteSMS
    else:
        agents["sms"] = SMSAgent


def train(checkout, root, arm, seed=17, allow_early=True, device="cpu"):
    import runners
    from runners.parallel_runner import ParallelRunner
    from utils.logging import Logger, get_logger
    register(arm)
    folder = root/arm
    folder.mkdir(exist_ok=False)
    cfg = native_config(checkout, arm, root, seed)
    cfg.update(device=device, use_cuda=device == "cuda")
    if arm == "native_varsms":
        from learners.sms_learner import SMSLearner
        source = inspect.getsource(SMSLearner.train)
        if not all(f"th.stack({name}, dim=1)" in source for name in ("inputs", "smvs")):
            raise ValueError("Native-VarSMS requires episode-major inputs and Shapley labels")
    write(folder/"config.json", cfg)
    early = root/"early.json"

    class TrackedRunner(ParallelRunner):
        def snapshot(self, dev_rate):
            out = folder/"checkpoints"/str(self.t_env)
            out.mkdir(parents=True, exist_ok=True)
            self.mac.save_models(str(out))
            sha = hashlib.sha256((out/"agent.th").read_bytes()).hexdigest()
            record = dict(steps=self.t_env, sha256=sha, dev_rate=dev_rate)
            write(out/"snapshot.json", record)
            return record

        def _log(self, returns, stats, prefix):
            if prefix == "test_":
                rate = stats.get("battle_won", 0)/stats["n_episodes"]
                rec = (dict(steps=self.t_env, dev_rate=rate) if arm in FOLLOWUP_ARMS
                       else self.snapshot(rate))
                print(json.dumps(dict(kind="official_dev", **rec, episodes=len(returns),
                                      score=float(np.mean(returns)))), flush=True)
                if allow_early and arm == "full" and rate > .8 and not early.exists():
                    write(early, dict(steps=self.t_env, rate=rate, sample=stats["n_episodes"]))
            super()._log(returns, stats, prefix)

        def run(self, test_mode=False):
            if not test_mode and early.exists():
                target = read(early)["steps"]
                reference = folder/"checkpoints"/str(target)/"snapshot.json"
                if self.t_env >= target and reference.exists():
                    write(folder/"done.json", dict(read(reference), early=True, trained_steps=self.t_env))
                    super().close_env()
                    raise EarlyCompletion
            return super().run(test_mode)

        def close_env(self):
            write(folder/"done.json", dict(self.snapshot(None), early=False, trained_steps=self.t_env))
            super().close_env()

    runners.REGISTRY["parallel"] = TrackedRunner
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    module = runpy.run_path(str(checkout/"src/run/on_off_run.py"))
    try:
        module["run_sequential"](SimpleNamespace(**cfg), Logger(get_logger()))
    except EarlyCompletion:
        pass


@torch.no_grad()
def locked_episode(mac, seed, t_env, count_paired_routes=False):
    env = ListenerSpeaker(17)
    env.reset(seed)
    first = [p.position for p in env.env.players]+[s.position for s in env.env.speakers]
    digest = hashlib.sha256(np.asarray(first, dtype="<i4").tobytes()).hexdigest()
    torch.manual_seed(seed+8817)
    mac.init_hidden(1)
    returns = packets = 0.
    paired_packets = 0
    for step in range(1, env.env._max_episode_steps+1):
        batch = StepBatch(obs=torch.from_numpy(env.get_obs())[None, None],
                          msg=torch.from_numpy(env.get_msg())[None, None],
                          avail_actions=torch.from_numpy(env.get_avail_actions())[None, None])
        actions = mac.select_actions(batch, t_ep=0, t_env=t_env, test_mode=True)[0]
        packets += float(mac.msg_count.sum())
        if count_paired_routes:
            paired_packets += int(mac.msg_count.diagonal(dim1=-2, dim2=-1).sum())
        score, done, info = env.step(actions.tolist())
        returns += score
        if done:
            result = dict(initial=digest, score=returns, matched=info["matched"], won=info["battle_won"],
                          bytes=int(packets)*8, steps=step)
            if count_paired_routes:
                result["paired_speaker_packets"] = paired_packets
            return result
    raise RuntimeError("Expected the native Listener–Speaker horizon")


def evaluate(root, arms=("zero", "full")):
    from controllers import REGISTRY
    out = root/"paired"
    out.mkdir(exist_ok=True)
    models, runs = {}, {}
    target = read(root/"early.json")["steps"] if (root/"early.json").exists() else None
    for arm in arms:
        folder = root/arm
        record = read(folder/"done.json")
        if target is not None:
            record = read(folder/"checkpoints"/str(target)/"snapshot.json")
        config = dict(read(folder/"config.json"), n_agents=4, n_actions=5, state_shape=8,
                      device="cpu", use_cuda=False)
        register(arm)
        mac = REGISTRY[config["mac"]]({"obs": {"vshape": 4}}, {"agents": 4}, SimpleNamespace(**config))
        path = folder/"checkpoints"/str(record["steps"])
        if hashlib.sha256((path/"agent.th").read_bytes()).hexdigest() != record["sha256"]:
            raise RuntimeError("Checkpoint digest mismatch")
        mac.load_models(str(path))
        mac.agent.eval()
        models[arm], runs[arm] = mac, record
    rows = []
    for index in range(128):
        seed = 82_717_000+index
        result = {arm: locked_episode(model, seed, runs[arm]["steps"], count_paired_routes=True)
                  for arm, model in models.items()}
        assert len({row["initial"] for row in result.values()}) == 1
        rows.append(result)
        write(out/f"{index:03}.json", result)
    metrics = {}
    for arm in models:
        data = [row[arm] for row in rows]
        metrics[arm] = dict(games=len(data), won=sum(row["won"] for row in data), matched=sum(row["matched"] for row in data),
                            mean_return=float(np.mean([row["score"] for row in data])),
                            bytes_per_team_step=sum(row["bytes"] for row in data)/sum(row["steps"] for row in data),
                            checkpoint=runs[arm])
    write(out/"result.json", dict(arms=metrics, early=target))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=("zero", "full", *FOLLOWUP_ARMS, "evaluate", "evaluate_followup"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--full-budget", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.checkout/"src"))
    sys.path.insert(0, str(a.checkout/"listener_speaker"))
    torch.set_num_threads(1)
    if a.arm == "evaluate":
        evaluate(a.root)
    elif a.arm == "evaluate_followup":
        evaluate(a.root, FOLLOWUP_ARMS)
    else:
        train(a.checkout, a.root, a.arm, a.seed, allow_early=not a.full_budget, device=a.device)


if __name__ == "__main__":
    main()
