"""Predict the receiver's action before estimating the team's benefit from a partner swap."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from compare import FrozenPolicy
from matched_compare import write
from paired_partners import environment, rollout
from short_action import load_router

OUT = Path("action_first_v1")
STAGES = (64,128,208)
WORLDS = 64
WORKERS = 12


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(124,64),nn.ReLU())
        self.action_head = nn.Linear(64,11)
        self.effect_head = nn.Sequential(nn.Linear(150,32),nn.ReLU(),nn.Linear(32,1))
        self.outcome_head = nn.Sequential(nn.Linear(75,32),nn.ReLU(),nn.Linear(32,2))

    def action(self,x):
        state = self.encoder(x)
        assert x[:,87:98].sum(1).min() >= 1
        logits = self.action_head(state).masked_fill(~x[:,87:98].bool(),-1e9)
        return state,logits

    def compare(self,a,b):
        left,la = self.action(a)
        right,lb = self.action(b)
        left = torch.cat((left,la.softmax(-1)),dim=-1)
        right = torch.cat((right,lb.softmax(-1)),dim=-1)
        effect = self.effect_head(torch.cat(((right-left).abs(),(right+left)*.5),dim=-1)).flatten()
        outcome = self.outcome_head(right)-self.outcome_head(left)
        return la,lb,effect,outcome


def tensor(rows):
    return (torch.tensor([r["anchor_x"] for r in rows]),torch.tensor([r["candidate_x"] for r in rows]),
            torch.tensor([r["anchor_action"] for r in rows]),torch.tensor([r["candidate_action"] for r in rows]),
            torch.tensor([int(r["candidate_won"])-int(r["anchor_won"]) for r in rows],dtype=torch.float32),
            torch.tensor([r["delta"] for r in rows],dtype=torch.float32))


def fit(policy):
    root = Path("paired_partners_v1")
    games = [json.loads((root/f"train_{i:03}.json").read_text()) for i in range(256)]
    validation = tensor([r for g in games[STAGES[-1]:] for r in g["rows"]])
    meta = {}
    for n in STAGES:
        a,b,ya,yb,win,delta = tensor([r for g in games[:n] for r in g["rows"]])
        changed = ya!=yb
        torch.manual_seed(1735)
        model = Model()
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005)
        pos_weight = (len(a)-changed.sum())/changed.sum()
        for _ in range(45):
            for i in torch.randperm(len(a)).split(64):
                la,lb,effect,_ = model.compare(a[i],b[i])
                loss = (F.cross_entropy(la,ya[i])+F.cross_entropy(lb,yb[i]))*.5
                loss += F.binary_cross_entropy_with_logits(effect,changed[i].float(),pos_weight=pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
        # Keep the action prediction fixed while learning the direction of the team effect.
        model.requires_grad_(False)
        model.outcome_head.requires_grad_(True)
        opt = torch.optim.AdamW(model.outcome_head.parameters(),lr=.001,weight_decay=.01)
        indices = changed.nonzero().flatten()
        for _ in range(40):
            for i in indices[torch.randperm(len(indices))].split(32):
                _,_,_,o = model.compare(a[i],b[i])
                loss = F.mse_loss(o[:,0],win[i]) + .3*F.smooth_l1_loss(o[:,1],delta[i]/5)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            av,bv,l,r,w,y = validation
            la,lb,effect,o = model.compare(av,bv)
            truth = l!=r
            pred = effect.sigmoid()>=.60
            order = effect.argsort(descending=True)
            ordered = truth[order]
            precision = (ordered.cumsum(0)/torch.arange(1,len(order)+1))[ordered].mean()
            meta[n] = dict(pairs=len(a),action_changed=int(changed.sum()),
                           steps=sum(g["steps"] for g in games[:n]),validation=len(truth),
                           validation_changed=int(truth.sum()),predicted_changed=int(pred.sum()),
                           true_positive=int((truth&pred).sum()),average_precision=float(precision),
                           predicted_action_accuracy=float(torch.cat((la.argmax(-1)==l,lb.argmax(-1)==r)).float().mean()))
        torch.save(dict(weights=model.state_dict(),actor=policy.digest),OUT/f"router_{n}.th")
    write(OUT/"training.json",meta)


class Router:
    def __init__(self, model):
        self.model = model

    def __call__(self, features, reference, keys):
        anchors = {i:int(reference[0,i].nonzero().item()) for i,j in keys}
        left = torch.stack([features[i,anchors[i]] for i,j in keys])
        right = torch.stack([features[i,j] for i,j in keys])
        _,_,effect,outcome = self.model.compare(left,right)
        probability = effect.sigmoid()
        priority = probability * (outcome[:,0] + .1*outcome[:,1])
        score = priority.masked_fill(probability<.60,0.)
        return [v if v > .02 and j!=anchors[i] else 0. for (i,j),v in zip(keys,score.tolist())]


@torch.no_grad()
def evaluate(policy,shard):
    import paired_partners

    def select(router, reference, features):
        keys = sorted(features)
        scores = router(features,reference,keys)
        second = reference.clone()
        for i in sorted({i for i,j in keys}):
            index = max((k for k,key in enumerate(keys) if key[0]==i),key=scores.__getitem__)
            if scores[index]>0:
                second[0,i].zero_()
                second[0,i,keys[index][1]] = True
        return second

    paired_partners.select = select
    sms = load_router(policy,"sms")
    arms = {"sms":None}
    for n in STAGES:
        ck = torch.load(OUT/f"router_{n}.th",map_location="cpu")
        assert ck["actor"]==policy.digest
        model = Model()
        model.load_state_dict(ck["weights"])
        arms[str(n)] = Router(model.eval())
    for world in range(shard,WORLDS,WORKERS):
        dest = OUT/f"test_{world:03}.json"
        if dest.exists():
            continue
        pair = {}
        for name,selector in arms.items():
            env = environment(policy,160000+world)
            try:
                pair[name],_ = rollout(policy,sms,env,selector=selector)
            finally:
                env.close()
        assert len({v["initial"] for v in pair.values()})==1
        write(dest,pair)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("all","fit","evaluate"))
    parser.add_argument("shard",type=int,nargs="?",default=0)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.command=="all":
        subprocess.run([sys.executable,__file__,"fit"],check=True)
        def evaluate_shard(i):
            with (OUT/f"worker_{i}.log").open("ab") as f:
                subprocess.run([sys.executable,__file__,"evaluate",str(i)],stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(evaluate_shard,range(WORKERS)))
        return
    sys.path.insert(0,str(Path("sms/src").resolve()))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["action_first"])
    torch.set_num_threads(1)
    policy = FrozenPolicy(Path("backbone"))
    if args.command=="fit":
        fit(policy)
    else:
        evaluate(policy,args.shard)


if __name__=="__main__":
    main()
