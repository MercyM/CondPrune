"""Shared recurrent QMIX policy and learner for no-communication and FullComm."""

from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn


class RecurrentQ(nn.Module):
    hidden_size = 64
    packet_size = 8

    def __init__(self, info, full, dead_noop):
        super().__init__()
        self.n = info["n_agents"]
        self.actions = info["n_actions"]
        self.full = full
        self.dead_noop = dead_noop
        ids = torch.arange(self.n)
        self.register_buffer("ids", torch.eye(self.n))
        self.register_buffer("peers", ids.expand(self.n, -1)[~torch.eye(self.n, dtype=torch.bool)]
                             .reshape(self.n, self.n - 1))
        self.input = nn.Linear(info["obs_shape"] + self.actions + self.n, self.hidden_size)
        self.gru = nn.GRU(self.hidden_size, self.hidden_size, batch_first=True)
        self.encoder = nn.Linear(self.hidden_size, self.packet_size)
        self.action = nn.Sequential(nn.Linear(self.hidden_size + (self.n - 1) * self.packet_size,
                                              self.hidden_size), nn.ReLU(), nn.Linear(self.hidden_size, self.actions))

    def hidden(self, obs, last, memory=None):
        b, t, n, _ = obs.shape
        x = torch.cat((obs, last, self.ids.expand(b, t, n, n)), dim=-1)
        x = self.input(x).relu().transpose(1, 2).reshape(b * n, t, self.hidden_size)
        hidden, memory = self.gru(x, memory)
        return hidden.reshape(b, n, t, self.hidden_size).transpose(1, 2), memory

    def forward(self, obs, last, legal, memory=None):
        # Observations and previous actions are local. Only the mixer sees global state.
        hidden, memory = self.hidden(obs, last, memory)
        b, t, n, _ = hidden.shape
        if self.full:
            alive = ~legal[..., 0] if self.dead_noop else torch.ones_like(legal[..., 0])
            route = alive.unsqueeze(-1) & alive[..., self.peers]
            peers = self.encoder(hidden).tanh()[..., self.peers, :]
            received = (peers * route.unsqueeze(-1)).flatten(-2)
            packets = route.sum((-1, -2))
        else:
            received = hidden.new_zeros(b, t, n, (n - 1) * self.packet_size)
            packets = torch.zeros_like(legal[..., 0, 0], dtype=torch.long)
        return self.action(torch.cat((hidden, received), -1)), memory, packets


def greedy(q, legal):
    return q.masked_fill(~legal, -torch.inf).argmax(dim=-1)


class Controller:
    def __init__(self, agent, anneal, warm=False):
        self.agent = agent
        self.anneal = anneal
        self.warm = warm
        self.action_selector = SimpleNamespace(epsilon=1.)

    def init_hidden(self, batch_size):
        self.memory = None

    @torch.no_grad()
    def select_actions(self, batch, t_ep, t_env, bs, test_mode=False):
        obs = batch["obs"][:, t_ep:t_ep + 1]
        legal = batch["avail_actions"][:, t_ep:t_ep + 1]
        last = torch.zeros_like(legal, dtype=obs.dtype)
        if t_ep:
            last.scatter_(-1, batch["actions"][:, t_ep - 1:t_ep], 1)
        q, self.memory, _ = self.agent(obs, last, legal, self.memory)
        eps = 0. if test_mode else (.05 if self.warm else 1. - .95 * min(1., t_env / self.anneal))
        self.action_selector.epsilon = eps
        actions = greedy(q, legal)
        if eps:
            random_actions = greedy(torch.rand_like(q), legal)
            actions = torch.where(torch.rand_like(q[..., 0]) < eps, random_actions, actions)
        return actions[bs, 0]


class Learner:
    def __init__(self, agent, mixer):
        self.agent, self.mixer = agent, mixer
        self.target_agent, self.target_mixer = deepcopy(agent), deepcopy(mixer)
        self.params = list(agent.parameters()) + list(mixer.parameters())
        self.optim = torch.optim.RMSprop(self.params, lr=.0005, alpha=.99, eps=.00001)
        self.updates = 0

    def update(self, batch):
        obs, legal, actions = batch["obs"], batch["avail_actions"], batch["actions"]
        last = obs.new_zeros(*actions.shape[:-1], self.agent.actions)
        last[:, 1:].scatter_(-1, actions[:, :-1], 1)
        q, _, _ = self.agent(obs, last, legal)
        chosen = q[:, :-1].gather(-1, actions[:, :-1]).squeeze(-1)
        value = self.mixer(chosen, batch["state"][:, :-1])
        with torch.no_grad():
            target_q, _, _ = self.target_agent(obs, last, legal)
            next_actions = greedy(q[:, 1:], legal[:, 1:])
            next_q = target_q[:, 1:].gather(-1, next_actions.unsqueeze(-1)).squeeze(-1)
            next_value = self.target_mixer(next_q, batch["state"][:, 1:])
            terminal = batch["terminated"][:, :-1]
            target = batch["reward"][:, :-1] + .99 * next_value.masked_fill(terminal, 0)
        valid = batch["filled"][:, :-1].bool() & batch["filled"][:, 1:].bool()
        loss = (value - target).square().masked_select(valid).mean()
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, 10)
        self.optim.step()
        self.updates += 1
        if self.updates % 200 == 0:
            self.target_agent.load_state_dict(self.agent.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        return float(loss.detach())
