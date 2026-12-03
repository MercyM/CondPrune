"""Fit two identical input-matched heads on the very same randomized SMACv2 requests."""
import argparse
import copy
import gzip
import hashlib
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compare import FrozenPolicy, fit, scorer

HERE = Path(__file__).resolve().parent
N_SHARDS = 8
EPISODES = 1024
WORLD_HASH = "5fb3844d651b3678958b11dc054d1039de099ce27d15cb0cebd0ef71835c9b85"


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def load_teacher(policy, run):
    from learners.sms_learner import SMSLearner
    from modules.critics.fmac_dueling_critic import FMACDuelingCritic
    from modules.mixers.dop import DopMixer
    state = torch.load(run/"final/teacher.th", map_location="cpu")
    args = copy.copy(policy.args)
    args.state_shape = state["state_shape"]
    scheme = {"obs":{"vshape":82}, "state":{"vshape":args.state_shape}}
    teacher = SimpleNamespace(args=args, target_mac=copy.deepcopy(policy.mac),
        critic1=FMACDuelingCritic(scheme,args), critic2=FMACDuelingCritic(scheme,args), mixer=DopMixer(args))
    teacher.target_mac.agent.load_state_dict(state["target"])
    for name in ["critic1","critic2","mixer"]:
        getattr(teacher,name).load_state_dict(state[name])
    return teacher, SMSLearner.shapley_message_value


def collect(policy, run, out, shard):
    from terran import make_env, StepBatch
    class TeacherBatch(StepBatch):
        max_seq_length = 1
        def __getitem__(self, key):
            if isinstance(key, tuple):
                assert key == (slice(None), slice(0,1))
                return self
            return super().__getitem__(key)
    teacher, estimate = load_teacher(policy, run)
    rng = random.Random(4017+shard)
    torch.manual_seed(7017+shard)
    env = make_env(**dict(policy.args.env_args, seed=5100+shard))
    records = []
    steps = 0
    try:
        for ep in range(shard,EPISODES,N_SHARDS):
            env.reset()
            trigger = rng.randrange(24)
            row = None
            for t in range(env.get_env_info()["episode_limit"]):
                b, first, second, features = policy.observe(env)
                if row is None and t >= trigger and features:
                    i = rng.choice(sorted({i for i,j in features}))
                    choices = sorted(j for k,j in features if k==i)
                    j = rng.choice(choices)
                    batch = TeacherBatch(b)
                    batch["state"] = torch.tensor(np.asarray(env.get_state(),dtype=np.float32))[None,None]
                    teacher.target_mac.init_hidden(1)
                    label_start=time.perf_counter()
                    smv = estimate(teacher,batch,0)[0,i,j]
                    weight = teacher.mixer.k(batch["state"])[0,0,i]
                    row = dict(episode=ep,step=t,receiver=i,partner=j, probability=1/len(choices),
                        feature=features[i,j].tolist(),sms_label=float(smv*weight),
                        sms_teacher_seconds=time.perf_counter()-label_start,team_return=0.)
                    second[0,i].zero_()
                    second[0,i,j]=True
                reward,done,_=env.step(policy.act(b,first,second))
                steps+=1
                if row is not None:
                    row["team_return"]+=float(reward)
                if done:break
            if row is not None: records.append(row)
    finally: env.close()
    write(out/f"train_{shard}.json",dict(records=records,steps=steps))


def decide(net, sms, features):
    second=sms.clone()
    keys=sorted(features)
    if not keys:return second
    scores=net(torch.stack([features[k] for k in keys])).flatten().tolist()
    by_receiver={}
    for (i,j),v in zip(keys,scores):
        by_receiver.setdefault(i,[]).append((v,j))
    for i,items in by_receiver.items():
        best=max(v for v,j in items)
        tied=[j for v,j in items if v==best]
        orig=int(sms[0,i].nonzero().item())
        second[0,i].zero_()
        second[0,i,orig if orig in tied else tied[0]]=True
    return second


def evaluate(policy,out,manifest,shard):
    from terran import make_env
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==WORLD_HASH
    nets={}
    for name in ("sms","p05"):
        saved=torch.load(out/name/"router.th",map_location="cpu")
        assert saved["actor"]==policy.digest
        net=scorer(saved["width"]);net.load_state_dict(saved["weights"]);nets[name]=net.eval()
    for world in json.loads(manifest.read_text())["scenarios"][shard::N_SHARDS]:
        target=out/f"world_{world['index']:03d}.json"
        if target.exists():continue
        pair={}
        for name in nets:
            seed=world["sc2_seed"]
            assert seed%1000==0
            env=make_env(**dict(policy.args.env_args,seed=seed//1000))
            try:
                reset=copy.deepcopy(world["reset_config"])
                for key in ("ally_start_positions","enemy_start_positions"):
                    reset[key]["item"]=np.asarray(reset[key]["item"])
                env.env.reset(reset)
                initial=hashlib.sha256(np.asarray(env.get_state(),dtype="<f4").tobytes()).hexdigest()
                ret=0.; packets=changed=actions_different=eligible=0
                for t in range(env.env.episode_limit):
                    b,first,sms,features=policy.observe(env)
                    masks={k:decide(net,sms,features) for k,net in nets.items()}
                    assert torch.equal(masks["sms"].sum(-1),masks["p05"].sum(-1))
                    acts={k:policy.act(b,first,m) for k,m in masks.items()}
                    ids={i for i,j in features}
                    eligible+=len(ids)
                    for i in ids:
                        diff=not torch.equal(masks["sms"][0,i],masks["p05"][0,i])
                        changed+=int(diff)
                        actions_different+=int(diff and acts["sms"][i]!=acts["p05"][i])
                    packets+=int((first|masks[name]).sum())
                    rew,done,info=env.step(acts[name]);ret+=float(rew)
                    if done:break
                assert done
                pair[name]=dict(initial=initial,won=bool(info.get("battle_won",False)),team_return=ret,
                         steps=t+1,bytes=32*packets,eligible=eligible,changed=changed,actions_different=actions_different)
            finally:env.close()
        assert pair["sms"]["initial"]==pair["p05"]["initial"]
        write(target,pair)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["all","collect","evaluate"])
    for k in ["sms","run","out","manifest"]:parser.add_argument(k,type=Path)
    parser.add_argument("--shard",type=int,default=0)
    a=parser.parse_args();a.out.mkdir(exist_ok=True)
    sys.path.insert(0,str(a.sms.resolve()/"src"))
    from absl import flags
    if not flags.FLAGS.is_parsed():flags.FLAGS(["paper05"])
    torch.set_num_threads(1)
    p=FrozenPolicy(a.run)
    if a.mode=="collect":
        with torch.no_grad():collect(p,a.run,a.out,a.shard)
    elif a.mode=="evaluate":
        with torch.no_grad():evaluate(p,a.out,a.manifest,a.shard)
    else:
        def stage(mode):
            def work(k):
                if mode=="collect" and (a.out/f"train_{k}.json").exists():return
                with (a.out/f"{mode}_{k}.log").open("ab") as log:
                    subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),mode,
                        str(a.sms),str(a.run),str(a.out),str(a.manifest),"--shard",str(k)],
                        stdout=log,stderr=subprocess.STDOUT,check=True)
            with ThreadPoolExecutor(N_SHARDS) as pool:list(pool.map(work,range(N_SHARDS)))
        stage("collect")
        parts=[json.loads((a.out/f"train_{k}.json").read_text()) for k in range(N_SHARDS)]
        rows=sorted((v for part in parts for v in part["records"]),key=lambda v:v["episode"])
        steps=sum(v["steps"] for v in parts)
        for name in ["sms","p05"]:
            d=a.out/name;d.mkdir(exist_ok=True)
            target="sms_label" if name=="sms" else "team_return"
            # Rank is invariant to a common positive affine transform. Learn
            # each target's scale on exactly the training split used by fit().
            training=[r[target] for r in rows if int.from_bytes(hashlib.sha256(
                f'17/{r["episode"]}'.encode()).digest()[:4],"little") % 5]
            center=float(np.mean(training))
            scale=float(np.std(training)) or 1.
            fit_start=time.perf_counter()
            fit([dict(row,team_return=(row[target]-center)/scale) for row in rows],17,d,p.digest,steps)
            desc=json.loads((d/"fit.json").read_text());desc["total_episodes"]=EPISODES
            desc.update(target=target,params=sum(v.numel() for v in scorer(124).parameters()),epochs=40,
                        training_mean=center,training_scale=scale,fit_seconds=time.perf_counter()-fit_start,
                        additional_teacher_seconds=sum(r["sms_teacher_seconds"] for r in rows) if name=="sms" else 0.)
            write(d/"fit.json",desc)
        stage("evaluate")
        pairs=[json.loads((a.out/f"world_{i:03d}.json").read_text()) for i in range(256)]
        summary=dict(samples=len(rows),env_steps=steps,training_episodes=EPISODES,
                     checkpoint=p.digest,scenarios=256)
        for name in ["sms","p05"]:
            summary[name]={k:sum(row[name][k] for row in pairs) for k in
                ["won","team_return","steps","bytes","eligible","changed","actions_different"]}
            summary[name]["mean_return"]=summary[name]["team_return"]/len(pairs)
            other="sms" if name=="p05" else "p05"
            summary[name]["exclusive"]=[i for i,v in enumerate(pairs) if v[name]["won"] and not v[other]["won"]]
        write(a.out/"summary.json",summary)


if __name__=="__main__":
    main()

