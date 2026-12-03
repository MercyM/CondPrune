"""Recurrent conditional partner selection with a centralized counterfactual teacher."""
import copy
from itertools import chain

import torch
import torch.nn.functional as F
from torch import nn


def masked_logits(values, legal):
    return values.masked_fill(~legal, torch.finfo(values.dtype).min)


def masked_mean(values, mask):
    weights = mask.expand_as(values).to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1)


class CACAgent(nn.Module):
    def __init__(self, args, obs_width):
        super().__init__()
        n, a, m = args.n_agents, args.n_actions, args.msg_dim
        self.n, self.a, self.m = n, a, m
        self.ally_start, self.ally_width = args.ally_start, args.ally_width
        ids = torch.arange(n)
        others = ids.expand(n, n)[~torch.eye(n, dtype=torch.bool)].view(n,-1)
        self.register_buffer("ids", torch.eye(n))
        self.register_buffer("others", others)
        self.register_buffer("order", (ids[None,:]-ids[:,None]) % n)
        self.fc = nn.Linear(obs_width+n,64)
        self.gru = nn.GRUCell(64,64)
        self.encoder = nn.Sequential(nn.Linear(64+obs_width+n,64),nn.ReLU(),nn.Linear(64,n*m))
        self.scorer = nn.Sequential(nn.Linear(64+a+n+m+n+self.ally_width,64),nn.LayerNorm(64),
                                    nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
        self.base = nn.Linear(64,a)
        self.message = nn.Sequential(nn.LayerNorm(64+n*m),nn.Linear(64+n*m,64),nn.ReLU(),nn.Linear(64,a))
        self.gate = nn.Linear(64,a)

    def hidden(self, observations, previous):
        inputs = torch.cat([observations,self.ids.expand(*observations.shape[:-2],self.n,self.n)],dim=-1)
        h = self.gru(self.fc(inputs).relu().flatten(0,-2),previous.flatten(0,-2))
        return h.view_as(previous)

    def sequence(self, observations):
        h = observations.new_zeros(observations.size(0),self.n,64)
        history = []
        for obs in observations.unbind(1):
            h = self.hidden(obs,h)
            history.append(h)
        return torch.stack(history,dim=1)

    def context(self, obs, legal, h):
        """Return per-recipient packet slots, masks, and request-time features."""
        n,m = self.n,self.m
        prefix = obs.shape[:-2]
        positions = self.ids.expand(*prefix,n,n)
        packets = self.encoder(torch.cat([h,obs,positions],dim=-1))
        packets = packets.reshape(*prefix,n,n,m).transpose(-3,-2)
        ally = obs[...,self.ally_start:self.ally_start+(n-1)*self.ally_width]
        ally = ally.reshape(*prefix,n,n-1,self.ally_width)
        scatter = self.others.expand(*prefix,n,n-1)
        visible = torch.zeros_like(positions,dtype=torch.bool).scatter(-1,scatter,ally[...,0]>0)
        visible &= legal.any(-1,keepdim=True) & ~legal[...,0:1]
        first_index = self.order.masked_fill(~visible,n).argmin(-1,keepdim=True)
        first = torch.zeros_like(visible).scatter(-1,first_index,True) & visible
        candidates = visible & ~first
        first_slots = packets * first.unsqueeze(-1)
        cand_attr = obs.new_zeros(*prefix,n,n,self.ally_width)
        cand_attr.scatter_(-2,scatter.unsqueeze(-1).expand_as(ally),ally)
        candidate_id = self.ids.expand(*prefix,n,n,n)
        receiver = torch.cat([h,legal.to(h.dtype),first.to(h.dtype),first_slots.sum(-2)],dim=-1)
        features = torch.cat([receiver.unsqueeze(-2).expand(*prefix,n,n,receiver.size(-1)),
                              candidate_id,cand_attr],dim=-1)
        return packets,first,candidates,features

    def route(self, candidates, features, epsilon=0.):
        scores = self.scorer(features).squeeze(-1)
        if epsilon:
            explore = torch.rand_like(scores[..., :1]) < epsilon
            scores = torch.where(explore,torch.rand_like(scores),scores)
        pick = masked_logits(scores,candidates).argmax(-1,keepdim=True)
        return torch.zeros_like(candidates).scatter(-1,pick,True) & candidates

    def q(self, h, slots):
        msg = slots.flatten(-2)
        return self.base(h)+self.gate(h).sigmoid()*self.message(torch.cat([h,msg],dim=-1))

    def alternatives(self, h, packets, first):
        # [..., receiver, candidate-or-empty, sender, packet-dimensionality]
        first_slots = packets * first.unsqueeze(-1)
        alternatives = first_slots.unsqueeze(-3) + packets.unsqueeze(-3)*self.ids.unsqueeze(-1)
        slots = torch.cat([alternatives,first_slots.unsqueeze(-3)],dim=-3)
        return self.q(h.unsqueeze(-2).expand(*h.shape[:-1],self.n+1,64),slots)


class JointCritic(nn.Module):
    """COMA-style centralized valuation of all 11 actions given teammate actions."""
    def __init__(self, args, obs_width):
        super().__init__()
        n,a = args.n_agents,args.n_actions
        self.n,self.a = n,a
        self.register_buffer("ids",torch.eye(n))
        self.net = nn.Sequential(nn.Linear(args.state_shape+n*obs_width+n*a+n,128),nn.ReLU(),
                                 nn.Linear(128,128),nn.ReLU(),nn.Linear(128,a))

    def forward(self, state, obs, actions):
        prefix = state.shape[:-1]
        n,a = self.n,self.a
        team = F.one_hot(actions,num_classes=a).to(state.dtype)
        others = team.unsqueeze(-3)*(1-self.ids).unsqueeze(-1)
        common = torch.cat([state,obs.flatten(-2)],dim=-1)
        return self.net(torch.cat([common.unsqueeze(-2).expand(*prefix,n,common.size(-1)),
                                   others.flatten(-2),self.ids.expand(*prefix,n,n)],dim=-1))


def td_lambda(reward, done, valid, bootstrap, gamma, trace):
    """Follow logged rewards until the next real transition is unavailable."""
    target = torch.empty_like(bootstrap)
    after = bootstrap[:,-1]
    next_valid = torch.zeros_like(valid[:,0])
    for t in reversed(range(reward.size(1))):
        continue_return = torch.where(next_valid,after,bootstrap[:,t])
        after = reward[:,t]+gamma*(1-done[:,t])*((1-trace)*bootstrap[:,t]+trace*continue_return)
        target[:,t] = after
        next_valid = valid[:,t]
    return target


def counterfactual_losses(agent,h,packets,first,candidates,features,legal,critic,valid,args):
    eligible = (candidates.sum(-1)>=2) & (legal.sum(-1)>1) & valid
    candidate_mask = candidates & eligible.unsqueeze(-1)
    alternatives = agent.alternatives(h,packets,first)
    action_mask = legal.unsqueeze(-2)
    log_policy = F.log_softmax(masked_logits(alternatives/args.temperature,action_mask),dim=-1)
    with torch.no_grad():
        values = (log_policy.exp()*critic.unsqueeze(-2)).sum(-1)
        candidate_value,empty = values[...,:agent.n],values[...,agent.n]
        center = (candidate_value*candidates).sum(-1,keepdim=True)/candidates.sum(-1,keepdim=True).clamp_min(1)
        advantage = candidate_value-center
        rank_weights = (advantage.unsqueeze(-1)-advantage.unsqueeze(-2)-args.rank_margin).relu()
        rank_weights *= candidate_mask.unsqueeze(-1)&candidate_mask.unsqueeze(-2)
        best = masked_logits(candidate_value,candidates).argmax(-1,keepdim=True)
        gain = (candidate_value.gather(-1,best).squeeze(-1)-empty).relu()
        teacher_log = F.log_softmax(masked_logits(critic/args.critic_temperature,legal),dim=-1)
        teacher = teacher_log.exp()
    scores = agent.scorer(features.detach()).squeeze(-1)
    regression = masked_mean(F.smooth_l1_loss(scores,advantage,reduction="none"),candidate_mask)
    diff = scores.unsqueeze(-1)-scores.unsqueeze(-2)
    pair_loss = (F.softplus(-diff)*rank_weights).sum()/rank_weights.sum().clamp_min(1)
    greedy = masked_logits(scores,candidates).argmax(-1)
    index = best.unsqueeze(-1).expand(*best.shape,agent.a)
    chosen_log = log_policy.gather(-2,index).squeeze(-2)
    # Mask before multiplication to avoid comparing sentinel logits for illegal actions.
    kl = ((teacher_log-chosen_log).masked_fill(~legal,0)*teacher).sum(-1)
    utilization = masked_mean(gain*kl,eligible)
    empty_action = alternatives[...,agent.n,:].masked_fill(~legal,-1e9).argmax(-1)
    chosen_action = alternatives.gather(-2,index).squeeze(-2).masked_fill(~legal,-1e9).argmax(-1)
    real_legal = candidate_mask.unsqueeze(-1) & action_mask
    best_action = alternatives[...,:agent.n,:].masked_fill(~action_mask,-1e9).argmax(-1)
    distinct = (best_action.unsqueeze(-1)!=best_action.unsqueeze(-2)) & (
        candidate_mask.unsqueeze(-1)&candidate_mask.unsqueeze(-2))
    metrics = dict(eligible=int(eligible.sum()), rank_agreement=int(((greedy==best.squeeze(-1))&eligible).sum()),
                   informative_rank_cases=int((rank_weights.flatten(-2)>0).any(-1).sum()),
                   candidate_slots=int(real_legal.any(-1).sum()),
                   candidates_can_change_action=int(distinct.flatten(-2).any(-1).sum()),
                   selected_changes_vs_one=int(((empty_action!=chosen_action)&eligible).sum()),
                   teacher_positive_gain=int(((gain>0)&eligible).sum()))
    return regression+args.rank_weight*pair_loss,utilization,metrics


class CACLearner:
    def __init__(self, agent, mixer, critic, args):
        self.agent,self.mixer,self.critic,self.args = agent,mixer,critic,args
        self.targets = tuple(copy.deepcopy(model).requires_grad_(False)
                             for model in (agent,mixer,critic))
        self.groups = [list(params) for params in
                       (chain(agent.fc.parameters(),agent.gru.parameters(),agent.encoder.parameters(),
                              agent.base.parameters(),agent.message.parameters(),agent.gate.parameters(),mixer.parameters()),
                        agent.scorer.parameters(),critic.parameters())]
        self.opt = torch.optim.Adam([p for group in self.groups for p in group],lr=args.lr)

    def update(self, batch, steps):
        a = self.args
        obs,state = batch["obs"],batch["state"]
        legal = batch["avail_actions"].bool()
        executed = batch["actions"][:,:-1].squeeze(-1)
        reward,done = batch["reward"][:,:-1],batch["terminated"][:,:-1].float()
        filled = batch["filled"].bool()
        valid = filled[:,:-1] & filled[:,1:]
        sent = batch["route"][:,:-1].bool()
        h = self.agent.sequence(obs)
        packets,first,candidates,features = self.agent.context(obs,legal,h)
        observed = first[:,:-1] | candidates[:,:-1]
        if (((sent & ~observed) | (first[:,:-1] & ~sent)) & valid.unsqueeze(-1)).any():
            raise ValueError("Replay route contains an invisible sender")
        expected_size = first[:,:-1].sum(-1)+candidates[:,:-1].any(-1)
        if ((sent.sum(-1)!=expected_size) & valid).any():
            raise ValueError("Replay route does not match the two-message protocol")
        legal_taken = legal[:,:-1].gather(-1,executed.unsqueeze(-1)).squeeze(-1)
        if (~legal_taken & valid).any():
            raise ValueError("Replay contains an illegal environment action")
        q_taken = self.agent.q(h[:,:-1],packets[:,:-1]*sent.unsqueeze(-1)).gather(-1,executed.unsqueeze(-1)).squeeze(-1)
        joint = self.mixer(q_taken,state[:,:-1])
        with torch.no_grad():
            target_actor,target_mixer,target_critic = self.targets
            th = target_actor.sequence(obs)
            tp,_,_,_ = target_actor.context(obs,legal,th)
            warm_only = getattr(a,"pure_warmup",False) or steps<a.warmup
            if warm_only:
                next_route = batch["route"][:,1:].bool()
            else:
                next_route = first[:,1:] | self.agent.route(candidates[:,1:],features[:,1:])
            greedy = masked_logits(self.agent.q(h[:,1:],packets[:,1:]*next_route.unsqueeze(-1)),
                                   legal[:,1:]).argmax(-1,keepdim=True)
            next_q = target_actor.q(th[:,1:],tp[:,1:]*next_route.unsqueeze(-1)).gather(-1,greedy).squeeze(-1)
            target_joint = reward + a.gamma*(1-done)*target_mixer(next_q,state[:,1:])
            bootstrap = target_critic(state[:,1:],obs[:,1:],greedy.squeeze(-1)).gather(-1,greedy).squeeze(-1)
            critic_target = td_lambda(reward,done,valid,bootstrap,a.gamma,a.trace)
        raw_critic = self.critic(state[:,:-1],obs[:,:-1],executed)
        critic_taken = raw_critic.gather(-1,executed.unsqueeze(-1)).squeeze(-1)
        loss_td = masked_mean((joint-target_joint).square(),valid)
        loss_critic = masked_mean((critic_taken-critic_target).square(),valid)
        loss_sel,loss_util = joint.new_zeros(()),joint.new_zeros(())
        metrics = {}
        if steps>=a.warmup:
            with torch.no_grad():
                teacher = target_critic(state[:,:-1],obs[:,:-1],executed)
            loss_sel,loss_util,metrics = counterfactual_losses(
                self.agent,h[:,:-1],packets[:,:-1],first[:,:-1],candidates[:,:-1],features[:,:-1],
                legal[:,:-1],teacher,valid,a)
        total = loss_td+a.critic_weight*loss_critic+a.selector_weight*loss_sel+a.util_weight*loss_util
        if not torch.isfinite(total):
            raise ValueError("Non-finite CAC-PS loss")
        self.opt.zero_grad()
        total.backward()
        for params in self.groups:
            torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            for live,target in zip((self.agent,self.mixer,self.critic),self.targets):
                for source,destination in zip(live.parameters(),target.parameters()):
                    destination.lerp_(source,a.target_rate)
        return dict(td=float(loss_td),critic=float(loss_critic),selector=float(loss_sel),
                    utilization=float(loss_util),**metrics)
