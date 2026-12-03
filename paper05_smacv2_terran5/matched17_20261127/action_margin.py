"""Predict action changes relative to the frozen actor's first-message action margins."""
import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import action_first as previous
from compare import FrozenPolicy
from matched_compare import decide, write
from paired_partners import environment, fingerprint, swap
from short_action import load_router

OUT = Path("action_margin_v1")
STAGES = previous.STAGES
WORKERS = 12
WORLDS = 64
THRESHOLD = .60


class Model(previous.Model):
    def __init__(self, actor):
        super().__init__()
        self.register_buffer("action_weight",actor.weight.detach().clone())
        self.register_buffer("action_bias",actor.bias.detach().clone())
        self.effect_head = nn.Sequential(nn.Linear(152,32),nn.ReLU(),nn.Linear(32,1))

    def action(self,x):
        # All entries are known before the second reply, including the sender
        # slot of the first reply. The second sender's message is still absent.
        slots = x[:,98:103,None] * x[:,None,103:111]
        base = F.linear(torch.cat((x[:,:87],slots.flatten(1)),dim=1),self.action_weight,self.action_bias)
        legal = x[:,87:98].bool()
        hidden = self.encoder(x)
        logits = (base + self.action_head(hidden)).masked_fill(~legal,-1e9)
        return hidden,logits

    def compare(self,a,b):
        left,la = self.action(a)
        right,lb = self.action(b)
        p,q = la.softmax(-1),lb.softmax(-1)
        left,right = torch.cat((left,p),dim=-1),torch.cat((right,q),dim=-1)
        overlap = (1-(p*q).sum(-1)).unsqueeze(1)
        different_top = (la.argmax(-1)!=lb.argmax(-1)).float().unsqueeze(1)
        signal = torch.cat(((right-left).abs(),(right+left)*.5,overlap,different_top),dim=-1)
        return la,lb,self.effect_head(signal).flatten(),self.outcome_head(right)-self.outcome_head(left)


def data():
    root = Path("paired_partners_v1")
    return [json.loads((root/f"train_{i:03}.json").read_text()) for i in range(256)]


def rows(games):
    return [r for g in games for r in g["rows"]]


def load_model(arm, policy):
    old = arm=="old05"
    ck = (Path("action_first_v1") if old else OUT)/f"router_{208 if old else arm}.th"
    saved = torch.load(ck,map_location="cpu")
    assert saved["actor"]==policy.digest
    model = previous.Model() if old else Model(policy.mac.agent.policy)
    model.load_state_dict(saved["weights"])
    return model.eval()


@torch.no_grad()
def predictions(model, inputs):
    a,b = inputs[:2]
    la,lb,z,_ = model.compare(a,b)
    return la.argmax(-1),lb.argmax(-1),z.sigmoid()


def diagnose(policy,games):
    a,b,ya,yb,*_ = previous.tensor(rows(games[208:]))
    pa,pb,p = predictions(load_model("old05",policy),(a,b))
    keys = ["seed","step","receiver","anchor","candidate","unit_bit","anchor_action",
            "candidate_action","predicted_anchor","predicted_candidate","effect_score","missed"]
    with (OUT/"old_missed.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        idx = 0
        for game in games[208:]:
            for row in game["rows"]:
                if ya[idx]!=yb[idx]:
                    writer.writerow([140000+game["world"],row["step"],row["receiver"],row["anchor"],
                        row["candidate"],int(a[idx,79:82].argmax()),int(ya[idx]),int(yb[idx]),
                        int(pa[idx]),int(pb[idx]),float(p[idx]),int(p[idx]<THRESHOLD)])
                idx+=1


def fit(policy):
    games = data()
    diagnose(policy,games)
    validation = previous.tensor(rows(games[208:]))
    meta = {}
    for n in STAGES:
        a,b,ya,yb,win,delta = previous.tensor(rows(games[:n]))
        changed = ya!=yb
        torch.manual_seed(1735)
        model = Model(policy.mac.agent.policy)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005)
        pos_weight = (~changed).sum()/changed.sum()
        for _ in range(45):
            for i in torch.randperm(len(a)).split(64):
                la,lb,effect,_ = model.compare(a[i],b[i])
                weight = 1.+2.*changed[i].float()
                errors = (F.cross_entropy(la,ya[i],reduction="none")+F.cross_entropy(lb,yb[i],reduction="none"))*.5
                loss = (errors*weight).sum()/weight.sum()
                loss += F.binary_cross_entropy_with_logits(effect,changed[i].float(),pos_weight=pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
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
        la,lb,p = predictions(model,validation)
        _,_,ref,alt,*_=validation
        truth = ref!=alt
        meta[n] = dict(steps=sum(g["steps"] for g in games[:n]),pairs=len(a),
                       positive=int(truth.sum()),detected=int((p>=THRESHOLD).sum()),
                       detected_positive=int(((p>=THRESHOLD)&truth).sum()),
                       action_accuracy=float(torch.cat((la==ref,lb==alt)).float().mean()))
        torch.save(dict(weights=model.state_dict(),actor=policy.digest),OUT/f"router_{n}.th")
    write(OUT/"training.json",meta)


def select(router, reference, features):
    keys = sorted(features)
    scores = router(features,reference,keys)
    result = reference.clone()
    for i in sorted({i for i,j in keys}):
        index = max((k for k,key in enumerate(keys) if key[0]==i),key=scores.__getitem__)
        if scores[index]>0:
            result[0,i].zero_()
            result[0,i,keys[index][1]] = True
    return result


def sample_predictions(policy, models, batch, first, reference, features, actions):
    comparisons, left, right = [], [], []
    for (i,j), feature in sorted(features.items()):
        k = int(reference[0,i].nonzero().item())
        if j==k:
            continue
        alt = policy.act(batch,first,swap(reference,i,j))
        comparisons.append((actions[i],alt[i]))
        left.append(features[i,k])
        right.append(feature)
    if not comparisons:
        return []
    packed = list(comparisons)
    for model in models:
        a,b,score = predictions(model,(torch.stack(left),torch.stack(right)))
        packed = [(*r,i,j,p) for r,i,j,p in zip(packed,a.tolist(),b.tolist(),score.tolist())]
    return packed


def play(policy,sms,router,env,models):
    env.reset()
    initial = fingerprint(env)
    score = 0.
    switches = changes = bytes_sent = 0
    diagnostics = []
    for t in range(env.get_env_info()["episode_limit"]):
        batch,first,base,features = policy.observe(env)
        reference = decide(sms,base,features)
        original = policy.act(batch,first,reference)
        second,actions = reference,original
        if router is not None and features:
            second = select(router,reference,features)
            assert torch.equal(second.sum(-1),reference.sum(-1))
            actions = policy.act(batch,first,second)
            switches += int((second!=reference).any(-1).sum())
            changes += sum(a!=b for a,b in zip(actions,original))
        elif models and t%3==0:
            diagnostics.extend(sample_predictions(policy,models,batch,first,reference,features,original))
        bytes_sent += int((first|second).sum())*32
        reward,done,info = env.step(actions)
        score += float(reward)
        if done:
            break
    if not done or "battle_won" not in info:
        raise RuntimeError("Missing valid game result")
    return dict(initial=initial,won=bool(info["battle_won"]),score=score,
                steps=t+1,bytes=bytes_sent,switches=switches,actions_changed=changes),diagnostics


@torch.no_grad()
def evaluate(policy,shard):
    from pysc2.lib.remote_controller import ConnectError
    sms = load_router(policy,"sms")
    models = {k:load_model(k,policy) for k in ("old05",*STAGES)}
    arms = {"sms":None,**{str(k):previous.Router(m) for k,m in models.items()}}
    for world in range(shard,WORLDS,WORKERS):
        dest = OUT/f"test_{world:03}.json"
        if dest.exists():
            continue
        results = {}
        for label,router in arms.items():
            for attempt in range(3):
                env = environment(policy,170000+world)
                try:
                    heldout = (models["old05"],models[208]) if label=="sms" else ()
                    results[label],samples = play(policy,sms,router,env,heldout)
                    if label=="sms":
                        results[label]["diagnostics"] = samples
                    break
                except ConnectError:
                    if attempt==2:
                        raise
                finally:
                    env.close()
        assert len({v["initial"] for v in results.values()})==1
        write(dest,results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("all","fit","evaluate"))
    parser.add_argument("shard",type=int,nargs="?",default=0)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.command=="all":
        if not (OUT/"training.json").exists():
            subprocess.run([sys.executable,__file__,"fit"],check=True)
        def job(i):
            with (OUT/f"worker_{i}.log").open("ab") as f:
                subprocess.run([sys.executable,__file__,"evaluate",str(i)],stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(job,range(WORKERS)))
        return
    sys.path.insert(0,str(Path("sms/src").resolve()))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["action_margin"])
    torch.set_num_threads(1)
    policy=FrozenPolicy(Path("backbone"))
    if args.command=="fit":
        fit(policy)
    else:
        evaluate(policy,args.shard)


if __name__=="__main__":
    main()
