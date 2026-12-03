"""Locked-start CAC-PS evaluation and single-partner environment replays."""
import argparse
import copy
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from cac_ps import CACAgent, JointCritic, masked_logits


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stage_models(run, stage, checkpoint_dir=None):
    config = read(run/"config.json")["model"]
    path = checkpoint_dir if checkpoint_dir is not None else run/"warmup" if stage=="warmup" else run
    summary = read(path/"summary.json")
    if hashlib.sha256((path/"checkpoint.th").read_bytes()).hexdigest()!=summary["sha256"]:
        raise ValueError("CAC-PS checkpoint digest mismatch")
    weights = torch.load(path/"checkpoint.th",map_location="cpu")
    assert weights["steps"]==summary["steps"]
    args = SimpleNamespace(**config)
    agent = CACAgent(args,82).eval()
    critic = JointCritic(args,82).eval()
    agent.load_state_dict(weights["agent"])
    critic.load_state_dict(weights["targets"][2])
    return args,agent,critic


def start(env, world):
    reset = copy.deepcopy(world["reset_config"])
    for k in ("ally_start_positions","enemy_start_positions"):
        reset[k]["item"] = np.asarray(reset[k]["item"])
    env.env.reset(reset)
    return hashlib.sha256(np.asarray(env.get_state(),dtype="<f4").tobytes()).hexdigest()


def run_game(env, world, args, agent, critic, stage, probe, intervention=None):
    from paired_partners import fingerprint
    initial = start(env,world)
    rng = torch.Generator().manual_seed(95699+world["index"])
    pick_probe = random.Random(286917+world["index"])
    h = torch.zeros(1,5,64)
    gaps,top_gaps = [],[]
    actions_changed = rank_hits = rank_total = sent = 0
    candidate_swaps = candidate_swaps_changed = 0
    score = 0.
    candidates_for_probe = []
    trace = []
    for t in range(env.get_env_info()["episode_limit"]):
        obs = torch.tensor(np.asarray(env.get_obs()),dtype=torch.float32)[None]
        legal = torch.tensor(env.get_avail_actions(),dtype=torch.bool)[None]
        h = agent.hidden(obs,h)
        packets,first,candidates,features = agent.context(obs,legal,h)
        selector_scores = agent.scorer(features).squeeze(-1)
        if stage=="warmup":
            # The scorer has not yet been trained. Use the same exploration
            # policy as in warmup with a fixed per-world random stream.
            selector_scores = torch.rand(selector_scores.shape,generator=rng)
        partners = masked_logits(selector_scores,candidates).argmax(-1,keepdim=True)
        if intervention is not None and t==intervention["step"]:
            i,j = intervention["receiver"],intervention["alternate"]
            assert int(partners[0,i,0])==intervention["reference"] and candidates[0,i,j]
            partners[0,i,0] = j
        second = torch.zeros_like(candidates).scatter(-1,partners,True) & candidates
        route = first | second
        assert (route.sum(-1)<=2).all()
        actions = masked_logits(agent.q(h,packets*route.unsqueeze(-1)),legal).argmax(-1)
        sent += int(route.sum())
        if t%3==0 and intervention is None:
            eligible = (candidates.sum(-1)>=2) & (legal.sum(-1)>1)
            if eligible.any():
                state = torch.tensor(np.asarray(env.get_state()),dtype=torch.float32)[None]
                values = critic(state,obs,actions)
                cq = agent.alternatives(h,packets,first)[...,:5,:]
                masked = masked_logits(cq/args.temperature,legal.unsqueeze(-2))
                estimates = (masked.softmax(-1)*values.unsqueeze(-2)).sum(-1)
                greedy = masked_logits(cq,legal.unsqueeze(-2)).argmax(-1)
                for i in eligible[0].nonzero().flatten().tolist():
                    choices = candidates[0,i].nonzero().flatten()
                    estimates_i = estimates[0,i,choices]
                    ranked,order = estimates_i.sort(descending=True)
                    gaps.append(float(ranked[0]-ranked[-1]))
                    top_gaps.append(float(ranked[0]-ranked[1]))
                    j0 = int(partners[0,i,0])
                    if ranked[0]-ranked[1]>args.rank_margin:
                        rank_total+=1
                        rank_hits+=int(int(choices[order[0]])==j0)
                    alternates = [int(j) for j in choices if greedy[0,i,j]!=actions[0,i]]
                    candidate_swaps+=len(choices)-1
                    candidate_swaps_changed+=len(alternates)
                    actions_changed+=int(bool(alternates))
                    if probe:
                        for j in alternates:
                            candidates_for_probe.append(dict(step=t,receiver=i,reference=j0,alternate=j,
                                reference_action=int(actions[0,i]),alternate_action=int(greedy[0,i,j]),
                                predicted=float(estimates[0,i,j]-estimates[0,i,j0])))
        stamp = fingerprint(env) if probe else ""
        reward,done,info = env.step(actions[0].tolist())
        score+=float(reward)
        if probe:
            trace.append((stamp,actions[0].tolist(),float(reward)))
        if done:
            break
    assert done and "battle_won" in info
    stats = dict(initial=initial,won=bool(info["battle_won"]),score=score,steps=t+1,bytes=sent*32,
                 gaps=gaps,top_gaps=top_gaps,actions_can_change=actions_changed,
                 candidate_swaps=candidate_swaps,candidate_swaps_changed=candidate_swaps_changed,
                 resolved_top=rank_total,top_matches=rank_hits)
    case = pick_probe.choice(candidates_for_probe) if candidates_for_probe else None
    return stats,trace,case


def from_start(args,world,fn):
    from pysc2.lib.remote_controller import ConnectError
    from terran import make_env
    assert world["sc2_seed"]%1000==0
    for attempt in range(3):
        env = make_env(**dict(args.env_args,seed=world["sc2_seed"]//1000))
        try:
            return fn(env)
        except ConnectError:
            if attempt==2:
                raise
        finally:
            env.close()


def evaluate(config):
    from matched_compare import WORLD_HASH, write
    if hashlib.sha256(config.manifest.read_bytes()).hexdigest()!=WORLD_HASH:
        raise ValueError("Expected the original locked 256-world test manifest")
    args,agent,critic = stage_models(config.run,config.stage)
    worlds = read(config.manifest)["scenarios"][config.shard::config.workers]
    for world in worlds:
        index = world["index"]
        dest = config.run/"paired_eval"/f"{config.stage}_{index:03}.json"
        if dest.exists():
            continue
        probe = index%4==0  # 64 prespecified starts, one true alternate per game at most.
        capt = lambda env: run_game(env,world,args,agent,critic,config.stage,probe)
        result,before,case = from_start(args,world,capt)
        sms = read(config.sms_results/f"world_{index:03}.json")["sms"]
        if result["initial"]!=sms["initial"]:
            raise ValueError(f"CAC-PS and corrected SMS have different initial states in world {index}")
        if case is not None:
            reexecute = lambda env: run_game(env,world,args,agent,critic,config.stage,True,case)
            other,after,_ = from_start(args,world,reexecute)
            t,i = case["step"],case["receiver"]
            assert before[:t]==after[:t] and before[t][0]==after[t][0]
            assert all(u==v for k,(u,v) in enumerate(zip(before[t][1],after[t][1])) if k!=i)
            assert before[t][1][i]==case["reference_action"] and after[t][1][i]==case["alternate_action"]
            case.update(actual=other["score"]-result["score"],won_before=result["won"],won_after=other["won"])
        result["probe"] = case
        write(dest,result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sms",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("sms_results",type=Path)
    parser.add_argument("stage",choices=("warmup","final"))
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--shard",type=int)
    config = parser.parse_args()
    out = config.run/"paired_eval"
    out.mkdir(exist_ok=True)
    if config.shard is None:
        def job(shard):
            with (out/f"{config.stage}_{shard}.log").open("ab") as log:
                cmd = [sys.executable,__file__,*sys.argv[1:],"--shard",str(shard)]
                subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(config.workers) as pool:
            list(pool.map(job,range(config.workers)))
        return
    sys.path.insert(0,str(config.sms.resolve()/"src"))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["CAC-PS locked evaluation"])
    torch.set_num_threads(1)
    with torch.no_grad():
        evaluate(config)


if __name__=="__main__":
    main()
