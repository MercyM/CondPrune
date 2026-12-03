"""Budget adapters of TarMAC and T2MAC on the shared PP actor and QMIX mixer."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from baselines import Learner, RecurrentQ, greedy

ARMS = ("tarmac", "t2mac")
BYTES = {"tarmac": (180, 16), "t2mac": (0, 28)}


class ExternalQ(RecurrentQ):
    def __init__(self, info, arm, t2_source):
        super().__init__(info, full=False, dead_noop=False)
        self.arm, self.peer_count = arm, self.n-1
        with torch.random.fork_rng(devices=[]):
            if arm == "tarmac":
                self.router = nn.ModuleDict({"signature": nn.Linear(64, 3), "query": nn.Linear(64, 3)})
            else:
                # Reuse the author's two-layer engagement head. The common
                # FullComm action network and hidden state retain their shapes.
                cls = runpy.run_path(str(Path(t2_source)))["RnnMsgAgent"]
                spec = SimpleNamespace(n_agents=self.n, n_actions=self.actions, rnn_hidden_dim=64,
                                       n_key=3, n_query=3, n_value=8)
                native = cls(info["obs_shape"]+self.n, spec)
                self.router = nn.Sequential(native.fc_msg_1, native.fc_msg_2)

    def routed(self, obs, last, legal, noise=None, memory=None):
        h, memory = self.hidden(obs, last, memory)
        packet = self.encoder(h).tanh().half().to(h.dtype)[..., self.peers, :]
        if self.arm == "tarmac":
            signatures = self.router["signature"](h).half().to(h.dtype)
            queries = self.router["query"](h)
            scores = (queries.unsqueeze(-2)*signatures[..., self.peers, :]).sum(-1)/(3**.5)
            packet = torch.cat((packet, scores.unsqueeze(-1)), -1)
        else:
            ids = self.ids.expand(*obs.shape[:-1], self.n)
            scores = self.router(torch.cat((obs, ids), -1)).gather(-1, self.peers.expand(*obs.shape[:-2], -1, -1))
            local = F.softplus(self.action(torch.cat((h, h.new_zeros(*h.shape[:-1], self.peer_count*8)), -1)))
            evidence = local.half().to(h.dtype)[..., self.peers, :]
            packet = torch.cat((packet, evidence), -1)
        route = torch.zeros_like(scores,dtype=torch.bool).scatter(-1,scores.topk(2,-1).indices,True)
        available = torch.ones_like(route)
        return h, memory, packet, available, torch.zeros_like(route), available, scores, route, None

    def q(self, h, packets, route):
        value = packets[..., :8]*route.unsqueeze(-1)
        if self.arm == "tarmac":
            score = packets[..., 8]
            weights = score.masked_fill(~route, -1e9).softmax(-1)
            value = value*weights.unsqueeze(-1)*route.sum(-1, keepdim=True).unsqueeze(-1)
        q = self.action(torch.cat((h,value.flatten(-2)),-1))
        if self.arm == "t2mac":
            selected = packets[..., 8:].detach()*route.unsqueeze(-1)
            total = selected.sum(-2)
            # The existing project adapter uses this equivalent form of
            # T2MAC's Dempster fusion for two independent opinions.
            pair = (total.square()-selected.square().sum(-2)).clamp_min(0)/2
            q = q+.05*(total+pair/self.actions)
        return q


class ExternalLearner(Learner):
    def __init__(self, agent, mixer):
        super().__init__(agent,mixer)
        self.label_rows = self.positive_labels = self.nonuniform = 0
        self.start_router = torch.cat([x.detach().flatten().clone() for x in agent.router.parameters()])

    def audit(self):
        return dict(eligible_receivers=self.label_rows, positive_targets=self.positive_labels,
                    distinct_target_rows=self.nonuniform,
                    router_weight_l2=float((torch.cat([p.detach().flatten() for p in self.agent.router.parameters()])
                                            -self.start_router).norm()))

    def update(self,batch,steps):
        obs, legal, actions = batch["obs"],batch["avail_actions"],batch["actions"]
        last=obs.new_zeros(*actions.shape[:-1],self.agent.actions)
        last[:,1:].scatter_(-1,actions[:,:-1],1)
        state=batch["state"]
        valid=batch["filled"][:,:-1].bool() & batch["filled"][:,1:].bool()
        h,_,p,_,_,_,scores,route,_=self.agent.routed(obs,last,legal)
        actual=batch["route"][:,:-1]
        q=self.agent.q(h[:,:-1],p[:,:-1],actual)
        chosen=q.gather(-1,actions[:,:-1]).squeeze(-1)
        values=self.mixer(chosen,state[:,:-1])
        with torch.no_grad():
            th,_,tp,*_=self.target_agent.routed(obs,last,legal)
            act=greedy(self.agent.q(h[:,1:],p[:,1:],route[:,1:]),legal[:,1:])
            tq=self.target_agent.q(th[:,1:],tp[:,1:],route[:,1:]).gather(-1,act.unsqueeze(-1)).squeeze(-1)
            next_value=self.target_mixer(tq,state[:,1:]).masked_fill(batch["terminated"][:,:-1],0)
            target=batch["reward"][:,:-1]+.99*next_value
        loss=(values-target).square().masked_select(valid).mean()
        if self.agent.arm=="t2mac":
            with torch.no_grad():
                own=F.softplus(self.agent.q(h,p,torch.zeros_like(route))).sum(-1,keepdim=True)
                evidence=p[...,8:].sum(-1)
                # Positive means uncertainty went down. Train Top-2 on
                # relative reductions, not on the sign-inverted binary test.
                u0=self.agent.actions/(self.agent.actions+own)
                delta=u0-self.agent.actions/(self.agent.actions+own+evidence)
                delta=delta[:,:-1][valid.expand_as(delta[:,:-1, :, 0])]
                self.label_rows+=delta.shape[0]
                self.positive_labels+=int((delta>0).sum())
                self.nonuniform+=int(((delta.amax(-1)-delta.amin(-1))>1e-6).sum())
                labels=delta/delta.sum(-1,keepdim=True).clamp_min(1e-8)
            logits=scores[:,:-1][valid.expand_as(scores[:,:-1,:,0])]
            loss=loss-(labels*logits.log_softmax(-1)).sum(-1).mean()
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params,10)
        self.optim.step()
        self.updates+=1
        if self.updates%200==0:
            self.target_agent.load_state_dict(self.agent.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        return float(loss.detach())
