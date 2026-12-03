"""QMIX-only updates for dynamic communication and its fixed random control."""
import copy

import torch
from cac_ps import masked_logits, masked_mean


def gate_sample(scores, candidates, noise):
    probability=(scores+noise).sigmoid()
    hard=(probability>=.5).to(probability.dtype)
    return (hard+probability-probability.detach())*candidates


class BudgetLearner:
    def __init__(self,agent,mixer,args):
        self.agent,self.mixer,self.args=agent,mixer,args
        self.targets=[copy.deepcopy(m).requires_grad_(False) for m in (agent,mixer)]
        self.params=list(agent.parameters())+list(mixer.parameters())
        self.opt=torch.optim.Adam(self.params,lr=args.lr)
        self.budget_weight=.5

    def update(self,batch,steps):
        del steps
        agent,mixer,args=self.agent,self.mixer,self.args
        obs,state=batch["obs"],batch["state"]
        legal=batch["avail_actions"].bool()
        taken=batch["actions"][:,:-1].long()
        reward,done=batch["reward"][:,:-1],batch["terminated"][:,:-1].float()
        filled=batch["filled"].bool()
        valid=filled[:,:-1]&filled[:,1:]
        sent=batch["route"].bool()
        h=agent.sequence(obs)
        packets,first,candidates,features=agent.context(obs,legal,h)
        f,c=first[:,:-1],candidates[:,:-1]
        logged=sent[:,:-1]
        if ((((logged&~(f|c))|(f&~logged))&valid.unsqueeze(-1)).any()
                or (~legal[:,:-1].gather(-1,taken).squeeze(-1)&valid).any()):
            raise ValueError("Invalid recorded actions or message route")
        budget=obs.new_zeros(())
        mean_open=obs.new_zeros(())
        if args.route_mode=="dynamic":
            logits=agent.scorer(features).squeeze(-1)
            noise=batch["gate_noise"][:,:-1]
            current=gate_sample(logits[:,:-1],c,noise)
            # The TD value is for the action and packets actually executed.
            # The soft term supplies the straight-through derivative.
            soft=(logits[:,:-1]+noise).sigmoid()*c
            route=logged.float()+soft-soft.detach()
            mean_open=masked_mean(current.sum(-1),c.any(-1)&valid)
            budget=(mean_open-1.).relu().square()
            next_route=first[:,1:] | ((logits[:,1:]>=0)&candidates[:,1:])
        else:
            route=logged
            next_route=sent[:,1:]
        q=agent.q(h[:,:-1],packets[:,:-1]*route.unsqueeze(-1)).gather(-1,taken).squeeze(-1)
        joint=mixer(q,state[:,:-1])
        with torch.no_grad():
            target,target_mixer=self.targets
            th=target.sequence(obs)
            tp,_,_,_=target.context(obs,legal,th)
            next_online=agent.q(h[:,1:],packets[:,1:]*next_route.unsqueeze(-1))
            greedy=masked_logits(next_online,legal[:,1:]).argmax(-1,keepdim=True)
            next_target=target.q(th[:,1:],tp[:,1:]*next_route.unsqueeze(-1)).gather(-1,greedy).squeeze(-1)
            goal=reward+args.gamma*(1-done)*target_mixer(next_target,state[:,1:])
        td=masked_mean((joint-goal).square(),valid)
        loss=td+self.budget_weight*budget
        if not torch.isfinite(loss):
            raise ValueError("Non-finite budget-QMIX loss")
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params,10.,error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            for live,target in zip((agent,mixer),self.targets):
                for source,destination in zip(live.parameters(),target.parameters()):
                    destination.lerp_(source,args.target_rate)
        return dict(td=float(td),budget=float(budget),predicted_extra=float(mean_open),
                    budget_weight=self.budget_weight)
