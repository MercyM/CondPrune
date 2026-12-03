"""Message routing for the shared Predator–Prey QMIX backbone."""

from itertools import product
from math import comb

import torch
from torch import nn

from baselines import Controller, Learner, RecurrentQ, greedy

ARMS = ("random2", "sms2", "condgate")
WARM_ARMS = ("fixed1", *ARMS)
HETERO_ARMS = ("fixed1", "random2", "sms2", "signaling_gate")
PRUNE_ARM = "condprune"
GATED_ARMS = ("condgate", "signaling_gate", PRUNE_ARM)
SIGNAL_BYTES = 60
SIGNAL_EXTRA_TARGET = .6875
PRUNE_BUDGET = 320


def prey_visible(obs):
    if obs.shape[-1] == 199:
        return (obs[..., 1:196:4] > 0).any(-1)
    return (obs[..., 1:27:3] > 0).any(-1)


def capture_ready(obs, legal):
    side, channels = (7, 4) if obs.shape[-1] == 199 else (3, 3)
    mid = side // 2
    grid = obs[..., :side*side*channels].reshape(*obs.shape[:-1], side, side, channels)
    prey = (grid[..., mid-1, mid, 1] + grid[..., mid+1, mid, 1]
            + grid[..., mid, mid-1, 1] + grid[..., mid, mid+1, 1]) > 0
    return prey & legal[..., 5]


class RoutedQ(RecurrentQ):
    def __init__(self, info, arm, scope="visible", gate_bias=.5):
        super().__init__(info, full=False, dead_noop=False)
        self.arm = arm
        self.scope = scope
        self.heterogeneous = info["obs_shape"] == 199
        self.gate_threshold = 0.
        self.sight = 1
        self.side = info.get("grid_size", 10)
        self.miss_penalty = info.get("miss_penalty", .5)
        self.prey_count = info.get("prey_count", 4)
        self.episode_limit = info["episode_limit"]
        self.peer_count = self.n - 1
        ids = torch.arange(self.n)
        self.register_buffer("cycle", (self.peers - ids[:, None]) % self.n, persistent=False)
        # The random arm has the same backbone and does not need a learned router.
        if arm in ("sms2", *GATED_ARMS):
            width = self.hidden_size + self.actions + self.packet_size + 2 + self.n + (scope == "global")
            if arm in ("signaling_gate", PRUNE_ARM):
                width += self.n + 2 + int(arm == "signaling_gate")
            with torch.random.fork_rng(devices=[]):
                self.router = nn.Sequential(nn.Linear(width, 48), nn.ReLU(), nn.Linear(48, 1))
                if arm == "signaling_gate":
                    self.signal_head = nn.Sequential(nn.Linear(self.hidden_size, 16), nn.ReLU(), nn.Linear(16, 1))
            if arm in GATED_ARMS:
                nn.init.constant_(self.router[-1].bias, gate_bias)
        if arm == "sms2":
            subsets = torch.tensor(list(product((False, True), repeat=self.peer_count)))
            weights = torch.zeros(len(subsets), self.peer_count)
            for row, subset in enumerate(subsets):
                size = int(subset.sum())
                for j, included in enumerate(subset):
                    k = size - int(included)
                    weights[row, j] = (1 if included else -1) / (self.peer_count * comb(self.peer_count - 1, k))
            self.register_buffer("subsets", subsets, persistent=False)
            self.register_buffer("shapley_weights", weights, persistent=False)

    def messages(self, obs, hidden):
        # The simulator resolves identities for local discovery. Offsets of
        # out-of-view agents are erased before any routing decision.
        positions = (obs[..., -2:] * (self.side - 1)).round()
        offsets = positions[..., self.peers, :] - positions.unsqueeze(-2)
        radius = 1 + 2 * obs[..., -3:-2] if self.heterogeneous else self.sight
        visible = (offsets.abs().amax(-1) <= radius) & (offsets != 0).any(-1)
        reachable = torch.ones_like(visible) if self.scope == "global" else visible
        fixed_slot = self.cycle.masked_fill(~reachable, self.n).argmin(-1, keepdim=True)
        first = torch.zeros_like(visible).scatter(-1, fixed_slot, True) & reachable
        packets = self.encoder(hidden).tanh()[..., self.peers, :]
        return packets, reachable, first, offsets.masked_fill(~visible.unsqueeze(-1), 0), visible

    def signal(self, hidden):
        return self.signal_head(hidden).sigmoid().squeeze(-1).to(torch.float16).to(hidden.dtype)

    def scores(self, hidden, legal, packets, first, offsets, visible, obs=None):
        anchor = (packets * first.unsqueeze(-1)).sum(-2)
        local = torch.cat((hidden, legal.to(hidden.dtype), anchor), -1)
        prefix = local.unsqueeze(-2).expand(*first.shape, local.shape[-1])
        ids = self.ids[self.peers].expand(*first.shape, self.n)
        features = (prefix, offsets, ids)
        if self.scope == "global":
            features = (*features, visible.to(hidden.dtype).unsqueeze(-1))
        if self.arm in ("signaling_gate", PRUNE_ARM):
            anchor_id = (ids * first.unsqueeze(-1)).sum(-2).unsqueeze(-2).expand_as(ids)
            ready = capture_ready(obs, legal).unsqueeze(-1).expand_as(first)
            scout = (self.heterogeneous & (self.peers < 2)).expand_as(first)
            hints = (ready.to(hidden.dtype), scout.to(hidden.dtype))
            if self.arm == "signaling_gate":
                hints += (self.signal(hidden)[..., self.peers],)
            extra = torch.stack(hints, -1)
            features = (*features, anchor_id, extra)
        return self.router(torch.cat(features, -1)).squeeze(-1)

    def route(self, remaining, scores, uniforms=None):
        if self.arm == "fixed1":
            return torch.zeros_like(remaining), None
        if self.arm in GATED_ARMS:
            noisy_logits = (scores - self.gate_threshold if uniforms is None
                            else scores + uniforms.clamp(1e-6, 1 - 1e-6).logit())
            soft = noisy_logits.sigmoid() * remaining
            hard = (noisy_logits >= 0) & remaining
            return hard, soft
        if self.arm == "random2":
            scores = uniforms
        best = scores.masked_fill(~remaining, -torch.inf).argmax(-1, keepdim=True)
        hard = torch.zeros_like(remaining).scatter(-1, best, True) & remaining
        return hard, None

    def routed(self, obs, last, legal, uniforms=None, memory=None):
        hidden, memory = self.hidden(obs, last, memory)
        packets, reachable, first, offsets, visible = self.messages(obs, hidden)
        remaining = reachable & ~first
        scores = (self.scores(hidden, legal, packets, first, offsets, visible, obs)
                  if self.arm in ("sms2", *GATED_ARMS) else None)
        extra, soft = self.route(remaining, scores, uniforms)
        return hidden, memory, packets, reachable, first, remaining, scores, extra, soft

    def q(self, hidden, packets, route):
        received = (packets * route.unsqueeze(-1)).flatten(-2)
        return self.action(torch.cat((hidden, received), -1))

    @torch.no_grad()
    def shapley(self, hidden, packets, reachable, legal):
        # Evaluate exact coalitions in bounded batches when every receiver can
        # reach every teammate. Unreachable senders act as dummy players.
        labels = []
        for h, p, r, mask in zip(hidden.split(1024), packets.split(1024),
                                 reachable.split(1024), legal.split(1024)):
            route = r[:, None] & self.subsets
            expanded = h[:, None].expand(-1, len(self.subsets), -1)
            utilities = self.q(expanded, p[:, None], route).masked_fill(~mask[:, None], -torch.inf).amax(-1)
            labels.append(utilities @ self.shapley_weights)
        return torch.cat(labels)


class RoutedController(Controller):
    def __init__(self, agent, anneal, warm=False):
        super().__init__(agent, anneal)
        self.comm_rng = torch.Generator().manual_seed(torch.initial_seed() + 8817)
        self.warm = warm

    @torch.no_grad()
    def select_actions(self, batch, t_ep, t_env, bs, test_mode=False):
        obs = batch["obs"][:, t_ep:t_ep + 1]
        legal = batch["avail_actions"][:, t_ep:t_ep + 1]
        last = torch.zeros_like(legal, dtype=obs.dtype)
        if t_ep:
            last.scatter_(-1, batch["actions"][:, t_ep - 1:t_ep], 1)
        uniforms = torch.rand((*obs.shape[:-1], self.agent.peer_count), generator=self.comm_rng)
        route_noise = uniforms if self.agent.arm != "sms2" else None
        h, self.memory, packets, _, first, _, _, extra, _ = self.agent.routed(
            obs, last, legal, route_noise, self.memory)
        route = first | extra
        batch.update({"route": route[bs], "route_noise": uniforms[bs]}, bs=bs, ts=t_ep, mark_filled=False)
        q = self.agent.q(h, packets, route)
        eps = 0. if test_mode else (.05 if self.warm else 1. - .95 * min(1., t_env / self.anneal))
        self.action_selector.epsilon = eps
        actions = greedy(q, legal)
        if eps:
            random_actions = greedy(torch.rand_like(q), legal)
            actions = torch.where(torch.rand_like(q[..., 0]) < eps, random_actions, actions)
        return actions[bs, 0]


class RoutedLearner(Learner):
    def __init__(self, agent, mixer, warm=False):
        super().__init__(agent, mixer)
        self.warm = warm
        self.budget_multiplier = 1.

    def budget_weight(self, steps):
        if self.warm:
            return self.budget_multiplier * min(steps / 100_000, 1.)
        return .5 if steps > 100_000 else 0.

    def update(self, batch, steps):
        obs, legal, actions = batch["obs"], batch["avail_actions"], batch["actions"]
        last = obs.new_zeros(*actions.shape[:-1], self.agent.actions)
        last[:, 1:].scatter_(-1, actions[:, :-1], 1)
        valid = batch["filled"][:, :-1].bool() & batch["filled"][:, 1:].bool()
        state = batch["state"]
        noise = batch["route_noise"] if self.agent.arm != "sms2" else None
        h, _, packets, reachable, first, remaining, scores, extra, soft = self.agent.routed(obs, last, legal, noise)
        route = first | extra
        behavior = batch["route"][:, :-1].to(h.dtype)
        if soft is not None:
            # Preserve what was delivered when the action was taken, with the
            # straight-through gradient of the Bernoulli Gumbel gate.
            behavior = behavior + (soft[:, :-1] - soft[:, :-1].detach())
        q = self.agent.q(h[:, :-1], packets[:, :-1], behavior)
        chosen = q.gather(-1, actions[:, :-1]).squeeze(-1)
        value = self.mixer(chosen, state[:, :-1])
        with torch.no_grad():
            # The final bootstrap frame has no behavior action, but its route
            # is reconstructed from the observation and a stored random draw.
            next_route = route[:, 1:]
            online_q = self.agent.q(h[:, 1:], packets[:, 1:], next_route)
            next_actions = greedy(online_q, legal[:, 1:])
            target_h, _ = self.target_agent.hidden(obs, last)
            target_packets = self.target_agent.encoder(target_h).tanh()[..., self.agent.peers, :]
            target_q = self.target_agent.q(target_h[:, 1:], target_packets[:, 1:], next_route)
            next_q = target_q.gather(-1, next_actions.unsqueeze(-1)).squeeze(-1)
            next_value = self.target_mixer(next_q, state[:, 1:])
            target = batch["reward"][:, :-1] + .99 * next_value.masked_fill(batch["terminated"][:, :-1], 0)
        loss = (value - target).square().masked_select(valid).mean()
        if self.agent.arm == "sms2":
            eligible = (remaining[:, :-1].sum(-1) >= 2) & valid
            if eligible.any():
                with torch.no_grad():
                    labels = self.target_agent.shapley(target_h[:, :-1][eligible],
                                                       target_packets[:, :-1][eligible],
                                                       reachable[:, :-1][eligible], legal[:, :-1][eligible])
                    # Select corresponding (batch, time, receiver) weights before
                    # multiplying each sender's label. No time-major flatten.
                    weights = self.target_mixer.k(state[:, :-1])[eligible]
                    weighted_labels = labels * weights.unsqueeze(-1)
                    router_h = h[:, :-1].detach()
                    router_packets = packets[:, :-1].detach()
                    offsets, visible = self.agent.messages(obs[:, :-1], router_h)[3:]
                sms_scores = self.agent.scores(router_h, legal[:, :-1], router_packets,
                                               first[:, :-1], offsets, visible)[eligible]
                candidate = remaining[:, :-1][eligible]
                loss = loss + (sms_scores - weighted_labels).square().masked_select(candidate).mean()
        elif self.agent.arm in GATED_ARMS and self.budget_weight(steps) > 0:
            eligible = remaining[:, :-1].any(-1) & valid
            if eligible.any():
                gates = extra[:, :-1].to(h.dtype) + (soft[:, :-1] - soft[:, :-1].detach())
                mean_open = gates.sum(-1).masked_select(eligible).mean()
                if self.agent.arm == PRUNE_ARM:
                    target_open = PRUNE_BUDGET/(32*self.agent.n)-1.
                else:
                    target_open = SIGNAL_EXTRA_TARGET if self.agent.arm == "signaling_gate" else 1.
                loss = loss + self.budget_weight(steps) * (mean_open - target_open).relu().square()
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, 10)
        self.optim.step()
        self.updates += 1
        if self.updates % 200 == 0:
            self.target_agent.load_state_dict(self.agent.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        return float(loss.detach())
