"""Audit local and QMIX value signs on the 100 previously executed swaps."""
import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from evaluate_cac_ps import from_start, read, stage_models, start
from cac_ps import masked_logits
from matched_compare import write


def revalue(env, world, case, ref, agent, mixer, fingerprint):
    assert start(env,world)==ref["random"]["initial"]
    h=torch.zeros(1,5,64)
    rng=torch.Generator().manual_seed(95699+world["index"])
    for t,(stamp,actions,reward) in enumerate(ref["trace"]):
        obs=torch.tensor(np.asarray(env.get_obs()),dtype=torch.float32)[None]
        legal=torch.tensor(env.get_avail_actions(),dtype=torch.bool)[None]
        h=agent.hidden(obs,h)
        packets,first,candidates,_=agent.context(obs,legal,h)
        rand=torch.rand(candidates.shape,generator=rng)
        picked=masked_logits(rand,candidates).argmax(-1,keepdim=True)
        second=torch.zeros_like(candidates).scatter(-1,picked,True)&candidates
        q=masked_logits(agent.q(h,packets*(first|second).unsqueeze(-1)),legal)
        assert q.argmax(-1).flatten().tolist()==actions
        if t%3==0 and ((candidates.sum(-1)>=2)&(legal.sum(-1)>1)).any():
            env.get_state()
        assert stamp==fingerprint(env), (world["index"],t)
        if t==case["step"]:
            i,j=case["receiver"],case["alternate"]
            assert int(picked[0,i,0])==case["reference"] and candidates[0,i,j]
            alt=second.clone()
            alt[0,i].zero_()
            alt[0,i,j]=True
            q_alt=masked_logits(agent.q(h,packets*(first|alt).unsqueeze(-1)),legal)
            assert q_alt[0,i].argmax().item()==case["alternate_action"]
            expected=q.max(-1).values
            swapped=q_alt.max(-1).values
            global_state=torch.tensor(np.asarray(env.get_state()),dtype=torch.float32)[None,None]
            return dict(local=float(swapped[0,i]-expected[0,i]),
                        mixer=float(mixer(swapped[:,None],global_state)-mixer(expected[:,None],global_state)))
        actual,done,_=env.step(actions)
        assert not done and float(actual)==reward
    raise ValueError("Intervention step missing from reference")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("sms","run","manifest","evaluation","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--shards",type=int,default=12)
    p.add_argument("--shard",type=int)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.shard is None:
        import subprocess
        def work(i):
            with (a.out/f"shard_{i}.log").open("ab") as stream:
                subprocess.run([sys.executable,__file__,*sys.argv[1:],"--shard",str(i)],stdout=stream,stderr=stream,check=True)
        with ThreadPoolExecutor(a.shards) as pool:
            list(pool.map(work,range(a.shards)))
        indices=read(a.evaluation/"probe_indices.json")
        rows=[read(a.out/f"value_{i:03}.json") for i in indices]
        with (a.out/"逐条价值差.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        changed=[r for r in rows if abs(r["actual"])>1e-6]
        assert len(rows)==100 and len(changed)==71
        results={k:dict(right=sum(r[k]*r["actual"]>0 and abs(r[k])>1e-6 for r in changed),
                        ties=sum(abs(r[k])<=1e-6 for r in changed)) for k in ("local","mixer")}
        write(a.out/"summary.json",dict(replays=len(rows),changed=len(changed),**results))
        return
    sys.path.insert(0,str(a.sms.resolve()/"src"))
    from absl import flags
    from modules.mixers.qmix import QMixer
    from paired_partners import fingerprint
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["qmix-probe"])
    torch.set_num_threads(1)
    args,agent,_=stage_models(a.run,"final")
    mixer=QMixer(args).eval()
    mixer.load_state_dict(torch.load(a.run/"checkpoint.th",map_location="cpu")["mixer"])
    worlds=read(a.manifest)["scenarios"]
    with torch.no_grad():
        for i in read(a.evaluation/"probe_indices.json")[a.shard::a.shards]:
            dest=a.out/f"value_{i:03}.json"
            if dest.exists():
                continue
            case=read(a.evaluation/f"probe_{i:03}.json")
            ref=read(a.evaluation/f"scan_{i:03}.json")
            value=from_start(args,worlds[i],lambda env:revalue(env,worlds[i],case,ref,agent,mixer,fingerprint))
            write(dest,dict(world=i,actual=case["actual"],**value))


if __name__=="__main__":
    main()
