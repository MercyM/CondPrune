"""Run the single interface check or a formal shared-backbone training seed."""
import argparse
import gzip
import hashlib
import json
import random
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf8")


@torch.no_grad()
def check_episode(env, args, out):
    from controllers.sms_controller import SMSMAC
    from terran import StepBatch
    info = env.get_env_info()
    args.n_agents, args.n_actions = info["n_agents"], info["n_actions"]
    mac = SMSMAC({"obs": {"vshape": info["obs_shape"]}}, {"agents": args.n_agents}, args)
    mac.init_hidden(1)
    env.reset()
    total_messages, total_reward, eligible = 0, 0.0, 0
    with gzip.open(out / "episode.jsonl.gz", "wt", encoding="utf8") as f:
        for step in range(info["episode_limit"]):
            obs = torch.from_numpy(np.asarray(env.get_obs(), dtype=np.float32))[None, None]
            avail = torch.tensor(env.get_avail_actions())[None, None]
            batch = StepBatch(obs=obs, avail_actions=avail)
            acts = mac.select_actions(batch, 0, args.start_msg_select_timestep, test_mode=True)[0]
            actual = mac.msg_count[0].bool()
            seen = mac.agent.visible(obs[:, 0])[0]
            scores = mac.agent.selector(mac._build_inputs(batch, 0))[0]
            # Independent reconstruction using the environment's per-ally feature block.
            first, second = [], []
            for i in range(args.n_agents):
                others = [j for j in range(args.n_agents) if j != i]
                raw = obs[0, 0, i]
                allowed = [j for k,j in enumerate(others)
                           if raw[args.ally_start + k * args.ally_width].item() == 1]
                assert allowed == seen[i].nonzero().flatten().tolist()
                assert not any(avail[0,0,j,0] for j in allowed)
                if avail[0,0,i,0]:
                    assert not allowed
                ordered = sorted(allowed, key=lambda j: (j-i) % args.n_agents)
                one = ordered[0] if ordered else None
                candidates = sorted(ordered[1:])
                two = max(candidates, key=lambda j: scores[i,j].item()) if candidates else None
                assert set(actual[i].nonzero().flatten().tolist()) == {j for j in (one,two) if j is not None}
                assert avail[0,0,i,acts[i]]
                first.append(one)
                second.append(two)
                eligible += int(len(candidates) >= 2)
            messages = int(actual.sum())
            assert args.msg_dim == 8 and mac.agent.fc1.weight.element_size() == 4
            # In the pinned Terran observation the last three local features encode own type.
            role = obs[0,0,:,-3:].tolist()
            target = avail[0,0,:,6:].any(-1).tolist()
            reward, done, result = env.step(acts.tolist())
            total_messages += messages
            total_reward += float(reward)
            row = dict(step=step, obs=obs[0,0].tolist(), avail=avail[0,0].tolist(),
                       first=first, second=second, actions=acts.tolist(), own_type=role,
                       can_heal=[bool(t and r[2]) for t,r in zip(target,role)],
                       can_attack=[bool(t and (r[0] or r[1])) for t,r in zip(target,role)],
                       payload_bytes=32*messages, reward=float(reward), done=bool(done))
            f.write(json.dumps(row) + "\n")
            if done:
                break
    assert done and total_messages > 0
    return dict(steps=step+1, messages=total_messages, payload_bytes=32*total_messages,
                eligible_receiver_steps=eligible, episode_return=total_reward,
                won=bool(result.get("battle_won",False)), env_info=info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["layout", "check", "train"])
    for key in ("sms", "smac", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--seed", type=int, choices=[17,29,43,59,71], default=17)
    a = parser.parse_args()
    src = a.sms.resolve() / "src"
    sys.path.insert(0, str(src))
    from envs import REGISTRY as envs
    from modules.agents import REGISTRY as agents
    from runners.parallel_runner import ParallelRunner
    from utils.logging import Logger, get_logger
    from terran import BudgetSMSAgent, make_env, observation_layout
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["paper05"])
    envs["terran5"] = make_env
    agents["terran_sms"] = BudgetSMSAgent
    config = {}
    for path in (src/"config/default.yaml", a.smac/"smacv2/examples/configs/sc2_gen_terran.yaml",
                 src/"config/algs/sms.yaml"):
        config.update(yaml.safe_load(path.read_text()))
    out = a.out.resolve()
    config.update(env="terran5", agent="terran_sms", name="sms_terran5",
                  seed=a.seed, use_cuda=False, device="cpu", use_tensorboard=False,
                  obs_last_action=False, t_max=5000000, test_interval=50000,
                  local_results_path=str(out), unique_token=f"sms_seed{a.seed}")
    config["env_args"]["seed"] = a.seed
    env = make_env(**config["env_args"])
    try:
        config["ally_start"], config["ally_width"] = observation_layout(env)
        # The environment constructor seeds RNGs. Reset the learner's independent RNGs.
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.set_num_threads(1)
        if a.mode == "layout":
            print(json.dumps(dict(env_info=env.get_env_info(), ally_start=config["ally_start"],
                                  ally_width=config["ally_width"])))
            return
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"config.json", config)
        if a.mode == "check":
            summary = check_episode(env, SimpleNamespace(**config), out)
            write_json(out/"summary.json", summary)
            print(json.dumps(summary))
            return
    finally:
        env.close()
    close = ParallelRunner.close_env
    def finish(runner):
        close(runner)
        final = out / "final"
        final.mkdir()
        runner.mac.save_models(final)
        write_json(final/"summary.json", dict(steps=runner.t_env, seed=a.seed,
                   agent_sha256=hashlib.sha256((final/"agent.th").read_bytes()).hexdigest()))
    ParallelRunner.close_env = finish
    run = runpy.run_path(str(src/"run/on_off_run.py"))
    run["run_sequential"](SimpleNamespace(**config), Logger(get_logger()))


if __name__ == "__main__":
    main()
