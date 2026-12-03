"""Check candidate axes, local inputs and gradient paths without launching SC2."""
from types import SimpleNamespace

import torch

from cac_ps import CACAgent, JointCritic, counterfactual_losses, td_lambda


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    args = SimpleNamespace(n_agents=5,n_actions=11,msg_dim=8,ally_start=44,
                           ally_width=8,state_shape=120,temperature=.5,critic_temperature=.5,
                           rank_margin=.01,rank_weight=1.)
    agent = CACAgent(args,82)
    obs = torch.randn(2,3,5,82)
    obs[...,44:76:8] = 1.
    legal = torch.ones(2,3,5,11,dtype=torch.bool)
    legal[...,0] = False
    h = agent.sequence(obs)
    packets,first,candidates,features = agent.context(obs,legal,h)
    assert features.shape == (2,3,5,5,101)
    assert (first.sum(-1)==1).all() and (candidates.sum(-1)==3).all()
    alternative = agent.alternatives(h,packets,first)
    assert alternative.shape == (2,3,5,6,11)
    for sender in range(5):
        mask = first | agent.ids[sender].bool()
        direct = agent.q(h,packets*mask.unsqueeze(-1))
        assert torch.allclose(alternative[...,sender,:][candidates[...,sender]],direct[candidates[...,sender]],atol=1e-6)
    assert torch.allclose(alternative[...,5,:],agent.q(h,packets*first.unsqueeze(-1)),atol=1e-6)

    changed = obs.clone()
    changed[...,2,1] += 5.
    new_h = agent.sequence(changed)
    newer,_,_,local = agent.context(changed,legal,new_h)
    # Recipient 0 first asks 1. Agent 2's private observations can change its
    # unsent packet, without changing receiver 0's input to the scorer.
    assert torch.equal(features[...,0,:,:],local[...,0,:,:])
    assert not torch.equal(packets[...,0,2,:],newer[...,0,2,:])

    critic = JointCritic(args,82)
    state = torch.randn(2,3,120)
    actions = torch.randint(1,11,(2,3,5))
    value = critic(state,obs,actions)
    modify = actions.clone()
    modify[...,0] = (actions[...,0]+1)%11
    assert torch.equal(value[...,0,:],critic(state,obs,modify)[...,0,:])
    valid = torch.ones(2,3,1,dtype=torch.bool)
    selector,utilization,stats = counterfactual_losses(
        agent,h,packets,first,candidates,features,legal,value.detach(),valid,args)
    assert stats["eligible"] == 30
    selector.backward(retain_graph=True)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in agent.scorer.parameters())
    assert all(p.grad is None for p in agent.encoder.parameters())
    assert all(p.grad is None for p in critic.parameters())
    utilization.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in agent.encoder.parameters())

    rewards = torch.tensor([[[1.],[2.],[999.]]])
    done = torch.tensor([[[0.],[1.],[0.]]])
    filled = torch.tensor([[[True],[True],[False]]])
    bootstrap = torch.tensor([[[10.],[20.],[30.]]])
    targets = td_lambda(rewards,done,filled,bootstrap,.5,.5)
    assert torch.allclose(targets[:,:2],torch.tensor([[[4.],[2.]]]))
    print("CAC-PS candidate layout, no private-message leakage, critic invariance, gradients and TD(lambda): OK")


if __name__=="__main__":
    main()
