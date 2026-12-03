"""Evaluate both 1.5M routes on the locked openings and count their delivered bytes."""
import argparse
import csv
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from cac_ps import CACAgent, masked_logits
from evaluate_cac_ps import from_start, read, start
from matched_compare import WORLD_HASH, write


def load(run):
    config=read(run/"config.json")
    meta=read(run/"summary.json")
    path=run/"checkpoint.th"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"] and meta["steps"]>=1500000
    args=SimpleNamespace(**config["model"])
    actor=CACAgent(args,82).eval()
    saved=torch.load(path,map_location="cpu")
    assert "critic" not in saved
    actor.load_state_dict(saved["agent"])
    return args,actor


def play(env,world,actor,dynamic):
    initial=start(env,world)
    rng=torch.Generator().manual_seed(95699+world["index"])
    h=torch.zeros(1,5,64)
    score=0.
    payload=0
    tally=torch.zeros(3,4,dtype=torch.long)
    histogram=torch.zeros(5,dtype=torch.long)
    for t in range(env.get_env_info()["episode_limit"]):
        obs=torch.tensor(np.asarray(env.get_obs()),dtype=torch.float32)[None]
        legal=torch.tensor(env.get_avail_actions(),dtype=torch.bool)[None]
        h=actor.hidden(obs,h)
        packets,first,candidates,features=actor.context(obs,legal,h)
        if dynamic=="open":
            second=candidates
        elif dynamic=="closed":
            second=torch.zeros_like(candidates)
        elif dynamic:
            second=(actor.scorer(features).squeeze(-1)>=0)&candidates
        else:
            noise=torch.rand(candidates.shape,generator=rng)
            i=masked_logits(noise,candidates).argmax(-1,keepdim=True)
            second=torch.zeros_like(candidates).scatter(-1,i,True)&candidates
        live=~legal[...,0]
        eligible=candidates.any(-1)
        extra=second.sum(-1)
        targets=legal[...,6:].any(-1)
        medic=obs[...,-1]>.5
        for j,group in enumerate((targets&~medic,targets&medic,~targets)):
            active=group&live
            with_candidates=active&eligible
            tally[j]+=torch.stack((active.sum(),(extra*active).sum(),
                                  with_candidates.sum(),(extra*with_candidates).sum()))
        histogram+=torch.bincount(extra[eligible],minlength=5)
        route=first|second
        payload+=int(route.sum())*32
        action=masked_logits(actor.q(h,packets*route.unsqueeze(-1)),legal).argmax(-1)
        reward,done,info=env.step(action.flatten().tolist())
        score+=float(reward)
        if done:
            break
    assert done and "battle_won" in info
    return dict(initial=initial,won=bool(info["battle_won"]),score=score,steps=t+1,
                payload_bytes=payload,tally=tally.tolist(),histogram=histogram.tolist())


def summarize(cfg):
    games=[read(cfg.out/f"world_{i:03d}.json") for i in range(256)]
    pairs={}
    categories=("可攻击","可治疗","无合法攻击或治疗目标")
    with (cfg.out/"256局胜负与通信.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(("开局","初态哈希","方法","胜","回报","团队步","实际消息字节"))
        for i,game in enumerate(games):
            for key,r in game.items():
                out.writerow((i,r["initial"],key,int(r["won"]),r["score"],r["steps"],r["payload_bytes"]))
    for key in ("dynamic","fixed"):
        rows=[r[key] for r in games]
        wins=sum(r["won"] for r in rows)
        extra=np.asarray([r["tally"] for r in rows]).sum(0)
        hist=np.asarray([r["histogram"] for r in rows]).sum(0)
        amount=sum(r["payload_bytes"] for r in rows)
        pairs[key]=dict(wins=wins,win_rate=wins/256,score=float(np.mean([r["score"] for r in rows])),
                        bytes_per_step=amount/sum(r["steps"] for r in rows),bytes_per_game=amount/256,
                        eligible=int(hist.sum()),avg_extra=float((hist*np.arange(5)).sum()/hist.sum()) if hist.sum() else None,
                        histogram=hist.tolist(),categories=dict(zip(categories,extra.tolist())),
                        training_steps=read((cfg.dynamic if key=="dynamic" else cfg.fixed)/"summary.json")["steps"])
    samples=np.array([[int(g["dynamic"]["won"])-int(g["fixed"]["won"]),
                       g["dynamic"]["score"]-g["fixed"]["score"]] for g in games])
    ids=np.random.default_rng(20261128).integers(256,size=(20000,256))
    ci=np.quantile(samples[ids].mean(1),[.025,.975],axis=0)
    pairs["paired"]=dict(win_delta=float(samples[:,0].mean()),score_delta=float(samples[:,1].mean()),
                         interval95=ci.tolist(),dynamic_only=int((samples[:,0]>0).sum()),
                         fixed_only=int((samples[:,0]<0).sum()))
    write(cfg.out/"summary.json",pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("sms","manifest","baseline","dynamic","fixed","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--shard",type=int)
    cfg=p.parse_args()
    assert hashlib.sha256(cfg.manifest.read_bytes()).hexdigest()==WORLD_HASH
    cfg.out.mkdir(parents=True,exist_ok=True)
    if cfg.shard is None:
        def job(i):
            with (cfg.out/f"shard_{i}.log").open("ab") as stream:
                subprocess.run([sys.executable,__file__,*sys.argv[1:],"--shard",str(i)],stdout=stream,stderr=stream,check=True)
        with ThreadPoolExecutor(cfg.workers) as pool:
            list(pool.map(job,range(cfg.workers)))
        summarize(cfg)
        return
    sys.path.insert(0,str(cfg.sms.resolve()/"src"))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["budget-qmix"])
    torch.set_num_threads(1)
    arms={"dynamic":load(cfg.dynamic),"fixed":load(cfg.fixed)}
    with torch.no_grad():
        for world in read(cfg.manifest)["scenarios"][cfg.shard::cfg.workers]:
            i=world["index"]
            dest=cfg.out/f"world_{i:03}.json"
            if dest.exists():
                continue
            case={k:from_start(args,world,lambda env:play(env,world,actor,k=="dynamic"))
                  for k,(args,actor) in arms.items()}
            initial=read(cfg.baseline/f"world_{i:03}.json")["sms"]["initial"]
            assert all(r["initial"]==initial for r in case.values())
            write(dest,case)


if __name__=="__main__":
    main()
