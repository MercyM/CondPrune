"""SMS Listener–Speaker environment with a shared, budget-matched QMIX adapter."""

from multiprocessing import current_process

import numpy as np
import torch
from torch import nn

from baselines import Controller, Learner, RecurrentQ, greedy


ARMS = ("zero", "full", "random2", "sms2", "signaling_gate")
PACKET_BYTES = 8
SIGNAL_BYTES = 32
TEAM_BUDGET = 64


class ListenerSpeaker:
    """Uses the registered author environment, with an adapter for its old API."""

    def __init__(self, seed, key="ListenerSpeaker-15x15-4-v1"):
        import gym
        import listener_speaker  # Registers the author's environments.
        from listener_speaker.listener_speaker_env import ListenerSpeakerEnv
        self.env = ListenerSpeakerEnv(**gym.spec(key).kwargs)
        worker = current_process()._identity
        self.seed = seed * 1000 + (worker[-1] if worker else 0)
        self.env.np_random = np.random.RandomState(self.seed)

    def reset(self, seed=None):
        if seed is not None:
            self.env.np_random = np.random.RandomState(seed)
        self.obs = self.env.reset()

    def step(self, actions):
        self.obs, rewards, done, info = self.env.step(actions)
        matched = sum(p.position == self.env.speakers[p.index].position for p in self.env.players)
        return float(sum(rewards)), all(done), dict(info, matched=matched, battle_won=matched == self.env.n_agents)

    def get_msg(self):
        # The simulator stores [sender, receiver * coordinate], as in SMS.
        return np.asarray(self.env.msg_from_speakers, dtype=np.float32)

    def get_obs(self):
        return np.asarray(self.obs, dtype=np.float32)

    def get_state(self):
        return np.concatenate(self.env.make_speaker_obs()).astype(np.float32)

    def get_avail_actions(self):
        return np.asarray(self.env.avail_actions, dtype=np.bool_)

    def get_env_info(self):
        n = self.env.n_agents
        return dict(n_agents=n, n_actions=len(self.env.action_set), obs_shape=n,
                    state_shape=2*n, episode_limit=self.env._max_episode_steps)

    def get_stats(self):
        return {}

    def close(self):
        self.env.close()


class ListenerQ(RecurrentQ):
    def __init__(self, info, arm):
        super().__init__(info, full=False, dead_noop=False)
        self.arm = arm
        self.gate_threshold = 0.
        self.encoder = nn.Identity()
        self.action = nn.Sequential(nn.Linear(self.hidden_size + 2*self.n, self.hidden_size),
                                    nn.ReLU(), nn.Linear(self.hidden_size, self.actions))
        if arm in ("sms2", "signaling_gate"):
            width = self.hidden_size + self.actions + (self.n if arm == "signaling_gate" else 0)
            with torch.random.fork_rng(devices=[]):
                self.router = nn.Sequential(nn.Linear(width, 48), nn.ReLU(), nn.Linear(48, self.n))
                if arm == "signaling_gate":
                    self.signal = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
                    nn.init.constant_(self.router[-1].bias, 2.)
        if arm == "sms2":
            from itertools import product
            from math import comb
            subsets = torch.tensor(list(product((False, True), repeat=self.n)))
            weights = torch.zeros(len(subsets), self.n)
            for i, subset in enumerate(subsets):
                size = int(subset.sum())
                for j, included in enumerate(subset):
                    k = size - int(included)
                    weights[i, j] = (1 if included else -1)/(self.n*comb(self.n-1, k))
            self.register_buffer("subsets", subsets, persistent=False)
            self.register_buffer("weights", weights, persistent=False)

    def packets(self, messages):
        return messages.unflatten(-1, (self.n, 2)).transpose(-3, -2) / 14.

    def signal_values(self, packets):
        # The author environment provides each speaker's own pair displacement.
        ids = torch.arange(self.n)
        own_pair = packets[..., ids, ids, :]
        return self.signal(own_pair).sigmoid().squeeze(-1).half().to(packets.dtype)

    def route(self, h, legal, packets, noise=None, warm_sms=False):
        shape = packets.shape[:-1]
        soft = scores = None
        if self.arm in ("zero", "full"):
            hard = torch.full(shape, self.arm == "full", dtype=torch.bool, device=h.device)
        elif self.arm == "signaling_gate":
            signals = self.signal_values(packets).unsqueeze(-2).expand(shape)
            scores = self.router(torch.cat((h, legal.to(h.dtype), signals), -1))
            logits = scores - self.gate_threshold if noise is None else scores + noise.clamp(1e-6, 1-1e-6).logit()
            soft = logits.sigmoid()
            hard = logits >= 0
        else:
            scores = noise if self.arm == "random2" or warm_sms else self.router(torch.cat((h, legal.to(h.dtype)), -1))
            hard = torch.zeros(shape, dtype=torch.bool, device=h.device)
            hard.scatter_(-1, scores.topk(2, dim=-1).indices, True)
        return hard, soft, scores

    def q(self, h, packets, route):
        delivered = (packets * route.unsqueeze(-1)).flatten(-2)
        return self.action(torch.cat((h, delivered), -1))

    @torch.no_grad()
    def shapley(self, h, packets, legal):
        shape = h.shape[:-1]
        rows = []
        for local, items, mask in zip(h.flatten(0, -2).split(1024), packets.flatten(0, -3).split(1024),
                                      legal.flatten(0, -2).split(1024)):
            hidden = local.unsqueeze(1).expand(-1, len(self.subsets), -1)
            alternative = self.q(hidden, items.unsqueeze(1), self.subsets)
            values = alternative.masked_fill(~mask.unsqueeze(1), -torch.inf).amax(-1)
            rows.append(values @ self.weights)
        return torch.cat(rows).reshape(*shape, self.n)


class ListenerController(Controller):
    def __init__(self, agent):
        super().__init__(agent, 150_000)
        self.comm_rng = torch.Generator().manual_seed(torch.initial_seed()+8817)

    @torch.no_grad()
    def select_actions(self, batch, t_ep, t_env, bs, test_mode=False):
        obs = batch["obs"][:, t_ep:t_ep+1]
        legal = batch["avail_actions"][:, t_ep:t_ep+1]
        last = torch.zeros_like(legal, dtype=obs.dtype)
        if t_ep:
            last.scatter_(-1, batch["actions"][:, t_ep-1:t_ep], 1)
        h, self.memory = self.agent.hidden(obs, last, self.memory)
        packets = self.agent.packets(batch["msg"][:, t_ep:t_ep+1])
        noise = torch.rand(packets.shape[:-1], generator=self.comm_rng)
        warm_sms = self.agent.arm == "sms2" and not test_mode and t_env < 200_000
        route, _, _ = self.agent.route(h, legal, packets, noise, warm_sms)
        batch.update({"route": route[bs], "route_noise": noise[bs]}, bs=bs, ts=t_ep, mark_filled=False)
        q = self.agent.q(h, packets, route)
        eps = 0. if test_mode else 1. - .95 * min(1., t_env/self.anneal)
        self.action_selector.epsilon = eps
        actions = greedy(q, legal)
        if eps:
            exploratory = greedy(torch.rand_like(q), legal)
            actions = torch.where(torch.rand_like(q[..., 0]) < eps, exploratory, actions)
        return actions[bs, 0]


class ListenerLearner(Learner):
    def update(self, batch, steps):
        obs, legal, actions = batch["obs"], batch["avail_actions"], batch["actions"]
        last = obs.new_zeros(*actions.shape[:-1], self.agent.actions)
        last[:, 1:].scatter_(-1, actions[:, :-1], 1)
        valid = batch["filled"][:, :-1].bool() & batch["filled"][:, 1:].bool()
        state = batch["state"]
        h, _ = self.agent.hidden(obs, last)
        packets = self.agent.packets(batch["msg"])
        warm_sms = self.agent.arm == "sms2" and steps < 200_000
        route, soft, _ = self.agent.route(h, legal, packets, batch["route_noise"], warm_sms)
        behavior = batch["route"][:, :-1].to(h.dtype)
        if soft is not None:
            behavior = behavior + (soft[:, :-1] - soft[:, :-1].detach())
        q = self.agent.q(h[:, :-1], packets[:, :-1], behavior)
        value = self.mixer(q.gather(-1, actions[:, :-1]).squeeze(-1), state[:, :-1])
        with torch.no_grad():
            next_route = route[:, 1:]
            online = self.agent.q(h[:, 1:], packets[:, 1:], next_route)
            next_act = greedy(online, legal[:, 1:])
            target_h, _ = self.target_agent.hidden(obs, last)
            target_q = self.target_agent.q(target_h[:, 1:], packets[:, 1:], next_route)
            target_q = target_q.gather(-1, next_act.unsqueeze(-1)).squeeze(-1)
            next_value = self.target_mixer(target_q, state[:, 1:])
            target = batch["reward"][:, :-1] + .99 * next_value.masked_fill(batch["terminated"][:, :-1], 0)
        loss = (value-target).square().masked_select(valid).mean()
        if self.agent.arm == "sms2" and steps >= 200_000:
            with torch.no_grad():
                labels = self.target_agent.shapley(target_h[:, :-1], packets[:, :-1], legal[:, :-1])
                labels *= self.target_mixer.k(state[:, :-1]).unsqueeze(-1)
            features = torch.cat((h[:, :-1].detach(), legal[:, :-1].to(h.dtype)), -1)
            error = (self.agent.router(features)-labels).square()
            loss = loss + error.masked_select(valid.unsqueeze(-1)).mean()
        if soft is not None:
            gates = route[:, :-1].to(h.dtype) + (soft[:, :-1] - soft[:, :-1].detach())
            mean_open = gates.sum(-1).masked_select(valid).mean()
            extra_target = (TEAM_BUDGET-SIGNAL_BYTES)/(self.agent.n*PACKET_BYTES)
            loss = loss + min(steps/100_000, 1.)*(mean_open-extra_target).relu().square()
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, 10)
        self.optim.step()
        self.updates += 1
        if self.updates % 200 == 0:
            self.target_agent.load_state_dict(self.agent.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        return float(loss.detach())
