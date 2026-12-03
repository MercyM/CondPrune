"""Fixed-payload adaptation of the authors' T2MAC P2P controller."""
import itertools

import torch
from torch.nn import functional as F

from components.action_selectors import REGISTRY as selectors
from controllers.tmac_p2p_comm_controller import VffacMAC


def packet(hidden):
    # A GRU state is bounded by [-1, 1]. Two four-bit components per byte.
    assert hidden.size(-1) == 64
    codes = ((hidden.detach().clamp(-1, 1) + 1) * 7.5).round().to(torch.uint8)
    packed = (codes[..., 0::2] << 4) | codes[..., 1::2]
    return packed


def unpack(packed):
    codes = torch.stack((packed >> 4, packed & 15), dim=-1).flatten(-2)
    return codes.float() / 7.5 - 1


class BudgetMAC(VffacMAC):
    def __init__(self, scheme, groups, args):
        self.args, self.n_agents = args, args.n_agents
        self._build_agents(self._get_input_shape(scheme))
        self.action_selector = selectors[args.action_selector](args)
        self.msg_optim = torch.optim.Adam(itertools.chain(
            self.agent.fc_msg_1.parameters(), self.agent.fc_msg_2.parameters()), lr=0.001)
        self.crit_fun = torch.nn.CrossEntropyLoss()
        self.update_gate = True

    def routes(self, obs, scores):
        n = self.n_agents
        ids = torch.arange(n, device=obs.device)
        peers = ids.expand(n, n)[~torch.eye(n, device=obs.device, dtype=torch.bool)].reshape(n, n-1)
        flags = obs[..., self.args.ally_start:self.args.ally_start+(n-1)*self.args.ally_width:self.args.ally_width] > 0
        visible = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, peers.expand_as(flags), flags)
        rank = ((ids[None, :] - ids[:, None]) % n).expand_as(visible)
        first = F.one_hot(rank.masked_fill(~visible, n).argmin(-1), n).bool() & visible
        left = visible & ~first
        second = F.one_hot(scores.detach().masked_fill(~left, -torch.inf).argmax(-1), n).bool() & left
        return first | second

    def aggregate_received(self, hidden, mask):
        # Each recipient reconstructs the official attention/evidence computation
        # from its own state and only the packets it actually received.
        batch, n, width = hidden.shape
        own = torch.eye(n, dtype=torch.bool, device=hidden.device).unsqueeze(0)
        known = mask | own
        packed = packet(hidden)
        decoded = unpack(packed)
        # Straight-through derivative of the encoder during centralized training.
        decoded = decoded + (hidden - hidden.detach())
        context = torch.where(own[..., None], hidden[:, None], decoded[:, None])
        context = context.masked_fill(~known[..., None], 0)
        key, value, query = self.agent.communicate(context)
        key = key.masked_fill(~known[..., None], 0)
        flat_keys = key.flatten(-2).unsqueeze(-2).expand(-1, -1, n, -1)
        logits = self.agent.fc_attn(torch.cat((query, flat_keys), -1))
        weight = logits.masked_fill(~known[:, :, None], -torch.inf).softmax(-1)
        combined = self.agent.fc_attn_combine(torch.cat((weight @ value, context), -1)).relu()
        evidence = self.agent.fc2(combined).relu()
        ids = torch.arange(n, device=hidden.device)
        local = evidence[:, ids, ids]
        # Dempster fusion in evidence coordinates for at most two remote opinions.
        # For common prior e=0, e12=e1+e2+e1*e2/K; matches upstream combine().
        with torch.no_grad():
            selected = evidence.detach() * mask[..., None]
            remote = selected.sum(2)
            pair_products = (remote.square() - selected.square().sum(2)).clamp_min(0) / 2
            remote = remote + pair_products / self.args.n_actions
            # Mirrors the upstream combine_message return and outer residual.
            residual = local.detach() + 0.1 * remote
            before = self.args.n_actions / (local.detach() + 1).sum(-1, keepdim=True)
            after = self.args.n_actions / (local.detach() + residual + 1).sum(-1, keepdim=True)
        return local + residual, after - before

    def forward(self, ep_batch, t, test_mode=False, counterfactual=False):
        inputs = self._build_inputs(ep_batch, t)
        self.hidden_states = self.agent(inputs, self.hidden_states)
        scores = self.agent.generate_send_prob(inputs)
        mask = self.routes(ep_batch["obs"][:, t], scores)
        q, delta = self.aggregate_received(self.hidden_states, mask)
        self.last_routes = mask.detach()
        if self.update_gate and not test_mode and torch.is_grad_enabled() and ep_batch.batch_size == self.args.batch_size:
            labels = self.generate_true_label(delta, mask)
            loss = self.crit_fun(labels, scores)
            self.msg_optim.zero_grad()
            loss.backward()
            self.msg_optim.step()
        if counterfactual:
            return q, self.agent.q_without_communication(self.hidden_states)
        return q
