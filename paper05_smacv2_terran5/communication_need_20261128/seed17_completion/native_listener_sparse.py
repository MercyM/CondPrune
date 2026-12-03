"""Budgeted communication on the author Listener–Speaker DOP trainer."""

import argparse
import hashlib
from itertools import product
import json
from math import comb
from pathlib import Path
import random
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from native_listener_dop import locked_episode, native_config, native_env
from train import read, write


ARMS = ("random2", "sms2", "signaling_gate")
PRUNE_ARM = "condprune"
SIGNAL_BYTES = 32
BUDGET = 64
SMS_WARMUP = 200_000


def compatible_env(**kwargs):
    env = native_env(**kwargs)
    get_available = env.get_avail_actions
    env.get_avail_actions = lambda: get_available().astype(np.int32)
    return env


def register(arm):
    from controllers import REGISTRY as controllers
    from controllers.sms_controller import SMSMAC
    from envs import REGISTRY as environments
    from learners import REGISTRY as learners
    from learners.sms_learner import SMSLearner
    from modules.agents import REGISTRY as agents
    from modules.agents.sms_agent import SMSAgent
    from utils.rl_utils import build_td_lambda_targets

    environments["listener_speaker"] = compatible_env
    gated = arm in ("signaling_gate", PRUNE_ARM)

    class SparseActor(SMSAgent):
        def __init__(self, input_shape, args, scheme):
            super().__init__(input_shape, args, scheme)
            assert not args.use_rnn and not args.obs_last_action and not args.obs_agent_id
            if arm == "signaling_gate":
                self.signal_head = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
            if gated:
                signal_width = args.n_agents if arm == "signaling_gate" else 0
                self.gate = nn.Sequential(nn.Linear(input_shape+args.n_actions+signal_width, 48),
                                          nn.ReLU(), nn.Linear(48, args.n_agents))
                nn.init.constant_(self.gate[-1].bias, 2.)

    class SparseMAC(SMSMAC):
        gate_threshold = 0.

        def inputs(self, batch, ts):
            obs = batch["obs"][:, ts]
            legal = batch["avail_actions"][:, ts].bool()
            packets = batch["msg"][:, ts].unflatten(-1, (self.n_agents, 2)).transpose(-3, -2)
            return obs, legal, packets

        def signal_values(self, packets):
            indices = torch.arange(self.n_agents, device=packets.device)
            own_pair = packets[..., indices, indices, :]/14.
            return self.agent.signal_head(own_pair).sigmoid().squeeze(-1).half().to(packets.dtype)

        def route(self, obs, legal, packets, steps, train_gate):
            if gated:
                features = (obs, legal.to(obs.dtype))
                if arm == "signaling_gate":
                    signal = self.signal_values(packets)
                    features += (signal.unsqueeze(-2).expand_as(packets[..., 0]),)
                logits = self.agent.gate(torch.cat(features, -1))
                if train_gate:
                    logits = logits + torch.rand_like(logits).clamp(1e-6, 1-1e-6).logit()
                    soft = logits.sigmoid()
                    return (logits >= 0).to(obs.dtype) + (soft - soft.detach())
                return (logits >= self.gate_threshold).to(obs.dtype)
            scores = (self.agent.selector(obs) if arm == "sms2" and steps >= SMS_WARMUP
                      else torch.rand_like(packets[..., 0]))
            return torch.zeros_like(scores).scatter_(-1, scores.topk(2, dim=-1).indices, 1.)

        def actor_logits(self, obs, legal, packets, mask):
            received = (packets*mask.unsqueeze(-1)).flatten(-2)
            return self.agent.policy(torch.cat((obs, received), -1)).masked_fill(~legal, -1e10)

        def policies(self, batch, ts, steps, train_gate):
            obs, legal, packets = self.inputs(batch, ts)
            route = self.route(obs, legal, packets, steps, train_gate)
            return self.actor_logits(obs, legal, packets, route).softmax(-1), route

        @torch.no_grad()
        def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
            obs, legal, packets = self.inputs(ep_batch, slice(t_ep, t_ep+1))
            route = self.route(obs, legal, packets, t_env, not test_mode)
            logits = self.actor_logits(obs, legal, packets, route)
            self.msg_count = route[:, 0]
            return self.action_selector.select_action(logits[bs, 0], legal[bs, 0], t_env, test_mode=test_mode)

    class SparseDOP(SMSLearner):
        def __init__(self, mac, scheme, logger, args):
            super().__init__(mac, scheme, logger, args)
            self.audit = dict(selector_rows=0, selector_nonzero_targets=0, actor_updates=0)
            if arm == "sms2":
                subsets = list(product((False, True), repeat=self.n_agents))
                self.subsets = torch.tensor(subsets)
                self.shapley_weights = torch.tensor([
                    [(1 if contains else -1)/(self.n_agents*comb(self.n_agents-1, sum(subset)-int(contains)))
                     for contains in subset] for subset in subsets])

        @staticmethod
        def coalition_q(critic, inputs, policies):
            n, actions = inputs.size(0), policies.size(-1)
            eye = torch.eye(actions, device=inputs.device).expand(n, -1, -1)
            offset = critic.v(inputs) - critic.a(torch.cat(
                (inputs[:, None].expand(-1, actions, -1), eye), -1)).mean(1)
            expanded = inputs[:, None].expand(-1, policies.size(1), -1)
            return critic.a(torch.cat((expanded, policies), -1)).squeeze(-1) + offset

        @torch.no_grad()
        def shapley_targets(self, batch, mask):
            obs, legal, packets = self.target_mac.inputs(batch, slice(None))
            active = mask.bool().expand_as(legal[..., 0])
            factors = self.mixer.k(batch["state"])[active]
            obs = obs[active]
            legal = legal[active]
            packets = packets[active]
            critic_inputs = self.critic1._build_inputs(batch)[active]
            subsets = self.subsets.to(obs.device)
            weights = self.shapley_weights.to(obs.device)
            contributions = []
            for local, avail, msgs, inputs in zip(obs.split(1024), legal.split(1024), packets.split(1024),
                                                  critic_inputs.split(1024)):
                policy = self.target_mac.actor_logits(
                    local[:, None].expand(-1, len(subsets), -1), avail[:, None], msgs[:, None], subsets
                ).softmax(-1)
                q1 = self.coalition_q(self.critic1, inputs, policy)
                q2 = self.coalition_q(self.critic2, inputs, policy)
                contributions.append(torch.minimum(q1, q2) @ weights)
            return obs, torch.cat(contributions)*factors[:, None]

        def train(self, batch, t_env, episode_num, off=False):
            previous = batch[:, :-1]
            state, rewards = previous["state"], previous["reward"]
            terminated = previous["terminated"].float()
            mask = previous["filled"].float()
            mask[:, 1:] *= 1-terminated[:, :-1]
            action = previous["actions_onehot"]
            with torch.no_grad():
                target_action = (self.target_mac.policies(batch, slice(None), t_env, True)[0]
                                 if off else batch["actions_onehot"])
                target_q = torch.minimum(self.target_critic1(batch, target_action)[0],
                                         self.target_critic2(batch, target_action)[0])
                target = self.target_mixer(target_q, batch["state"])
                target = build_td_lambda_targets(rewards, terminated, mask, target, self.n_agents,
                                                 self.args.gamma, 0 if off else self.args.lambd)
            q1 = self.mixer(self.critic1(previous, action)[0], state)
            q2 = self.mixer(self.critic2(previous, action)[0], state)
            critic_loss = .5*((q1-target).square()*mask + (q2-target).square()*mask).sum()/mask.sum()
            self.critic_optimiser.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
            self.critic_optimiser.step()
            if off:
                return

            pi, route = self.mac.policies(previous, slice(None), t_env, True)
            q = self.mixer(self.critic1(previous, pi)[0], state)
            loss = -(q*mask).sum()/mask.sum()
            mean_open = (route.sum(-1)*mask).sum()/(mask.sum()*self.n_agents)
            if gated:
                loss = loss + min(1., t_env/100_000)*F.relu(mean_open-1.).square()
            self.agent_optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
            self.agent_optimiser.step()
            self.audit["actor_updates"] += 1

            if arm == "sms2":
                inputs, labels = self.shapley_targets(previous, mask)
                selector_loss = self.train_msg_selector(inputs, labels)
                self.audit["selector_rows"] += len(inputs)
                self.audit["selector_nonzero_targets"] += int((labels.abs() > 1e-8).sum())
                self.mac.agent.update_selector(self.selector)
                self.logger.log_stat("selector_loss", selector_loss.item(), t_env)
            if episode_num-self.last_target_update_episode >= self.args.target_update_interval:
                self._update_targets()
                self.last_target_update_episode = episode_num
            if t_env-self.log_stats_t >= self.args.learner_log_interval:
                self.logger.log_stat("critic_loss", critic_loss.item(), t_env)
                self.logger.log_stat("actor_loss", loss.item(), t_env)
                self.logger.log_stat("training_bytes", mean_open.item()*self.n_agents*8+
                                     (SIGNAL_BYTES if arm == "signaling_gate" else 0), t_env)
                self.log_stats_t = t_env

    controllers["sms_mac"] = SparseMAC
    learners["sms_learner"] = SparseDOP
    agents["sms"] = SparseActor
    return SparseDOP


def train(checkout, root, arm, device, seed=17):
    import runners
    from runners.parallel_runner import ParallelRunner
    from utils.logging import Logger, get_logger

    learner_type = register(arm)
    configs = native_config(checkout, "full", root, seed)
    configs.update(name=f"{arm}_ls_dop", unique_token=arm, device=device, use_cuda=device == "cuda",
                   local_results_path=str(root/arm), enable_msg_selector=arm == "sms2",
                   start_msg_select_timestep=SMS_WARMUP)
    output = root/arm
    output.mkdir(exist_ok=False)
    write(output/"config.json", configs)

    class CaptureLearner(learner_type):
        def __init__(self, *args):
            super().__init__(*args)
            learner_holder.append(self)

    class RecordRunner(ParallelRunner):
        def _log(self, returns, stats, prefix):
            if prefix == "test_":
                result = dict(steps=self.t_env, mean_return=float(np.mean(returns)),
                              won=int(stats.get("battle_won", 0)), games=int(stats["n_episodes"]),
                              communication_rate=float(stats["communication_rate"]/stats["n_episodes"]),
                              **learner_holder[0].audit)
                write(output/"progress.json", result)
                print(json.dumps(result), flush=True)
            super()._log(returns, stats, prefix)

        def close_env(self):
            learner = learner_holder[0]
            learner.save_models(str(output))
            torch.save(dict(critic1=learner.critic1.state_dict(), critic2=learner.critic2.state_dict(),
                            critic_optimizer=learner.critic_optimiser.state_dict()), output/"critics.th")
            write(output/"done.json", dict(steps=self.t_env, **learner.audit,
                                           sha256=hashlib.sha256((output/"agent.th").read_bytes()).hexdigest()))
            super().close_env()

    from learners import REGISTRY as learners
    learner_holder = []
    learners["sms_learner"] = CaptureLearner
    runners.REGISTRY["parallel"] = RecordRunner
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    runpy.run_path(str(checkout/"src/run/on_off_run.py"))["run_sequential"](
        SimpleNamespace(**configs), Logger(get_logger()))


def cost(arm, rows):
    total_steps = sum(r["steps"] for r in rows)
    return sum(r["bytes"] for r in rows)/total_steps + (SIGNAL_BYTES if arm == "signaling_gate" else 0)


def calibrate(mac, steps, arm="signaling_gate"):
    seeds = range(82_719_000, 82_719_032)
    budget = 32 if arm == PRUNE_ARM else BUDGET
    broadcast = SIGNAL_BYTES if arm == "signaling_gate" else 0
    target = budget-2.
    evaluated = {}

    def evaluate_threshold(threshold):
        mac.gate_threshold = threshold
        return [locked_episode(mac, seed, steps) for seed in seeds]

    def measure(threshold):
        used = cost(arm, evaluate_threshold(threshold))
        evaluated[threshold] = used
        return used

    default_rows = evaluate_threshold(0.)
    default = cost(arm, default_rows)
    evaluated[0.] = default
    if all(row["bytes"] == (budget-broadcast)*row["steps"] for row in default_rows):
        # A learned one-message route can already achieve a stable 64 bytes.
        return dict(threshold=0., bytes_per_team_step=default, uncalibrated_bytes=default,
                    first_seed=min(seeds), games=len(seeds), target_bytes=budget,
                    points=[dict(threshold=0., bytes_per_team_step=default)])
    direction = -1 if default <= target else 1
    for distance in (1., 2., 4., 8., 16., 32., 64.):
        value = measure(direction*distance)
        if (value <= target) != (default <= target):
            break
    below = [threshold for threshold, used in evaluated.items() if used > target]
    above = [threshold for threshold, used in evaluated.items() if used <= target]
    if not below or not above:
        raise RuntimeError("Could not bracket the communication target on the development starts")
    lo, hi = max(below), min(above)
    for _ in range(9):
        mid = (lo+hi)*.5
        if measure(mid) <= target:
            hi = mid
        else:
            lo = mid
    used, threshold = max((used, threshold) for threshold, used in evaluated.items() if used <= target)
    mac.gate_threshold = threshold
    return dict(threshold=threshold, bytes_per_team_step=used, uncalibrated_bytes=default,
                first_seed=min(seeds), games=len(seeds), target_bytes=target,
                points=[dict(threshold=k, bytes_per_team_step=v) for k, v in evaluated.items()])


def evaluate(root, anchors, arms=ARMS):
    from controllers import REGISTRY
    out = root/"paired"
    out.mkdir(exist_ok=True)
    results = {}
    for arm in arms:
        folder = root/arm
        record = read(folder/"done.json")
        config = dict(read(folder/"config.json"), n_agents=4, n_actions=5, state_shape=8, device="cpu", use_cuda=False)
        if hashlib.sha256((folder/"agent.th").read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Checkpoint digest mismatch for {arm}")
        if record["steps"] < config["t_max"]:
            raise ValueError(f"Incomplete training for {arm}")
        register(arm)
        mac = REGISTRY["sms_mac"]({"obs": {"vshape": 4}}, {"agents": 4}, SimpleNamespace(**config))
        mac.load_models(str(folder))
        mac.agent.eval()
        calibration = calibrate(mac, record["steps"], arm) if arm in ("signaling_gate", PRUNE_ARM) else None
        rows = [locked_episode(mac, 82_717_000+index, record["steps"], count_paired_routes=True)
                for index in range(128)]
        for index, row in enumerate(rows):
            assert row["initial"] == read(anchors/f"{index:03}.json")["full"]["initial"]
        write(out/f"{arm}.json", rows)
        results[arm] = dict(games=len(rows), won=sum(r["won"] for r in rows), matched=sum(r["matched"] for r in rows),
                            mean_return=float(np.mean([r["score"] for r in rows])),
                            bytes_per_team_step=cost(arm, rows), calibration=calibration, checkpoint=record,
                            paired_speaker_packets=sum(r["paired_speaker_packets"] for r in rows),
                            possible_paired_speaker_packets=sum(r["steps"] for r in rows)*mac.n_agents)
    write(out/"result.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=(*ARMS, PRUNE_ARM, "evaluate"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--condprune-only", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(args.checkout/"src"), str(args.checkout/"listener_speaker")]
    torch.set_num_threads(1)
    if args.arm == "evaluate":
        evaluate(args.root, args.anchors, (PRUNE_ARM,) if args.condprune_only else ARMS)
    else:
        train(args.checkout, args.root, args.arm, args.device, args.seed)


if __name__ == "__main__":
    main()
