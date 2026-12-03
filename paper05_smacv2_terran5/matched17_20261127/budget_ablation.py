"""Force all optional gates open/closed on the locked starts for one checkpoint."""
import argparse
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from evaluate_budget_qmix import load, play
from evaluate_cac_ps import from_start, read
from matched_compare import WORLD_HASH, write


def summarize(cfg, modes):
    n=256
    games=[read(cfg.out/f"world_{i:03}.json") for i in range(n)]
    result={}
    for mode in modes:
        rows=[g[mode] for g in games]
        wins=sum(r["won"] for r in rows)
        payload=sum(r["payload_bytes"] for r in rows)
        result[mode]=dict(wins=wins,n=n,win_rate=wins/n,
                          score=float(np.mean([r["score"] for r in rows])),
                          bytes_per_step=payload/sum(r["steps"] for r in rows),
                          bytes_per_game=payload/n)
    target,ref=("dynamic","closed") if cfg.mode=="ablate" else ("dynamic","sms")
    delta=np.array([[int(g[target]["won"])-int(g[ref]["won"]),g[target]["score"]-g[ref]["score"]] for g in games])
    draw=np.random.default_rng(20261128).integers(n,size=(20000,n))
    result["paired"]=dict(target=target,reference=ref,target_only=int((delta[:,0]>0).sum()),
                         reference_only=int((delta[:,0]<0).sum()),delta=delta.mean(0).tolist(),
                         interval95=np.quantile(delta[draw].mean(1),[.025,.975],axis=0).tolist())
    if cfg.mode=="ablate":
        result["decision"]="stop" if result["closed"]["wins"]>=56 else "continue"
    result["checkpoint"]=read(cfg.run/"summary.json")
    write(cfg.out/"summary.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("sms","manifest","baseline","run","existing","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--mode",choices=("ablate","final"),default="ablate")
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--shard",type=int)
    cfg=p.parse_args()
    assert hashlib.sha256(cfg.manifest.read_bytes()).hexdigest()==WORLD_HASH
    modes=("dynamic","closed","open") if cfg.mode=="ablate" else ("dynamic","sms")
    cfg.out.mkdir(parents=True,exist_ok=True)
    if cfg.shard is None:
        def job(i):
            with (cfg.out/f"shard_{i}.log").open("ab") as stream:
                subprocess.run([sys.executable,__file__,*sys.argv[1:],"--shard",str(i)],stdout=stream,stderr=stream,check=True)
        with ThreadPoolExecutor(cfg.workers) as pool:
            list(pool.map(job,range(cfg.workers)))
        summarize(cfg,modes)
        return
    sys.path.insert(0,str(cfg.sms.resolve()/"src"))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["budget-ablation"])
    torch.set_num_threads(1)
    args,agent=load(cfg.run)
    with torch.no_grad():
        for world in read(cfg.manifest)["scenarios"][cfg.shard::cfg.workers]:
            i=world["index"]
            target=cfg.out/f"world_{i:03}.json"
            if target.exists():
                continue
            sms=read(cfg.baseline/f"world_{i:03}.json")["sms"]
            if cfg.mode=="ablate":
                case={"dynamic":read(cfg.existing/f"world_{i:03}.json")["dynamic"]}
                for key in ("closed","open"):
                    case[key]=from_start(args,world,lambda env:play(env,world,agent,key))
            else:
                case={"dynamic":from_start(args,world,lambda env:play(env,world,agent,True)),
                      "sms":dict(sms,score=sms["team_return"],payload_bytes=sms["bytes"])}
            assert all(r["initial"]==sms["initial"] for r in case.values())
            write(target,case)


if __name__=="__main__":
    main()
