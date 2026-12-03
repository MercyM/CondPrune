"""SMS adapter for the published SMACv2 Terran 5-vs-5 configuration."""
import copy
import random
from multiprocessing import current_process
from unittest.mock import patch

import numpy as np
import torch
from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper
from smacv2.env.starcraft2 import distributions
from modules.agents.sms_agent import SMSAgent


class StepBatch(dict):
    batch_size = 1
    device = "cpu"


def make_env(**kwargs):
    sight_fraction = float(kwargs.pop("sight_fraction", 1.0))
    worker_seed_offset = kwargs.pop("worker_seed_offset", True)
    if not 0 < sight_fraction <= 1:
        raise ValueError("sight_fraction must be in (0, 1]")
    identity = current_process()._identity
    worker = identity[-1] if identity and worker_seed_offset else 0
    seed = kwargs["seed"] * 1000 + worker
    random.seed(seed)
    np.random.seed(seed)
    kwargs = copy.deepcopy(kwargs)
    kwargs["seed"] = seed
    # The upstream generators call default_rng() without a seed, including
    # nested position samplers. Seed their construction without changing draws.
    streams = np.random.SeedSequence(seed)
    def seeded_generator():
        return np.random.default_rng(streams.spawn(1)[0])
    with patch.object(distributions, "default_rng", seeded_generator):
        env = StarCraftCapabilityEnvWrapper(**kwargs)
    if sight_fraction < 1:
        raw = env.env
        native_obs_agent = raw.get_obs_agent
        start = raw.get_obs_move_feats_size()
        enemies, enemy_width = raw.get_obs_enemy_feats_size()
        allies, ally_width = raw.get_obs_ally_feats_size()
        ally_start = start + enemies * enemy_width
        own_start = ally_start + allies * ally_width

        def narrow_obs(agent_id, fully_observable=False):
            obs = native_obs_agent(agent_id, fully_observable=fully_observable)
            for block in (obs[start:ally_start].reshape(enemies, enemy_width),
                          obs[ally_start:own_start].reshape(allies, ally_width)):
                # The native distance field is normalized by this unit's sight.
                block[block[:, 1] > sight_fraction] = 0
            return obs

        raw.get_obs_agent = narrow_obs
    return env


def observation_layout(env):
    raw = env.env
    enemy_count, enemy_width = raw.get_obs_enemy_feats_size()
    ally_count, ally_width = raw.get_obs_ally_feats_size()
    start = raw.get_obs_move_feats_size() + enemy_count * enemy_width
    assert ally_count == 4 and raw.n_agents == 5
    assert start + ally_count * ally_width + raw.get_obs_own_feats_size() == raw.get_obs_size()
    return start, ally_width


class BudgetSMSAgent(SMSAgent):
    def __init__(self, input_shape, args, scheme):
        super().__init__(input_shape, args, scheme)
        n = args.n_agents
        partners = [[j for j in range(n) if j != i] for i in range(n)]
        self.register_buffer("partners", torch.tensor(partners), persistent=False)
        indices = args.ally_start + torch.arange(n - 1) * args.ally_width
        self.register_buffer("visible_indices", indices, persistent=False)
        ids = torch.arange(n)
        self.register_buffer("cyclic_order", (ids[None, :] - ids[:, None]) % n, persistent=False)

    def visible(self, obs):
        batch, n, _ = obs.shape
        flags = obs.index_select(-1, self.visible_indices) > 0
        dst = torch.zeros(batch, n, n, device=obs.device, dtype=torch.bool)
        return dst.scatter_(2, self.partners.expand(batch, -1, -1), flags)

    def routes(self, visible, scores):
        rank = self.cyclic_order.expand_as(visible).masked_fill(~visible, visible.size(-1))
        first = torch.zeros_like(visible)
        first.scatter_(2, rank.argmin(-1, keepdim=True), True)
        first &= visible
        remaining = visible & ~first
        second = torch.zeros_like(visible)
        best = scores.masked_fill(~remaining, -torch.inf).argmax(-1, keepdim=True)
        second.scatter_(2, best, True)
        return first, second & remaining

    def forward(self, inputs, batch, t_ep, hidden_state=None, dropout=False,
                message_selector_on=False, msg_mask_agent=None, test_mode=False):
        visible = self.visible(batch["obs"][:, t_ep])
        if msg_mask_agent is None:
            if message_selector_on:
                scores = self.selector(inputs).detach()
            elif test_mode and not dropout:
                scores = -self.cyclic_order.float().expand_as(visible)
            else:
                scores = torch.rand(visible.shape, device=inputs.device)
            first, second = self.routes(visible, scores)
            mask = first | second
            if dropout:
                mask &= torch.rand(mask.shape, device=inputs.device) > self.args.dropout_rate
        else:
            # The author's offline Shapley teacher queries visible coalitions of
            # varying sizes. Only the executed policy is subject to the two-packet cap.
            mask = visible & msg_mask_agent.bool()
        mask = mask.to(inputs.dtype)
        logits, hidden, _ = super().forward(inputs, batch, t_ep, hidden_state,
                                            msg_mask_agent=mask, test_mode=test_mode)
        return logits, hidden, mask
