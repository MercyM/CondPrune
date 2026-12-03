"""Evaluate trained sparse routes against archived seed-17 locked starts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from baselines import greedy
from evaluate import fingerprint
from pp_routing import ARMS, RoutedQ, prey_visible
from predator_prey import PredatorPrey
from train import read, write


@torch.no_grad()
def episode(model, world):
    env = PredatorPrey(17)
    env.reset(seed=world["seed"])
    initial = fingerprint(env)
    rng = torch.Generator().manual_seed(91_000_000 + world["index"])
    last = torch.zeros(1, 1, model.n, model.actions)
    memory, score, packets, peak_packets = None, 0., 0, 0
    groups = {
        k: dict(agent_steps=0, extra_messages=0, eligible_agent_steps=0)
        for k in ("visible_prey", "no_visible_prey")
    }
    for step in range(50):
        obs = torch.as_tensor(np.asarray(env.get_obs()), dtype=torch.float32)[None, None]
        legal = torch.as_tensor(np.asarray(env.get_avail_actions()), dtype=torch.bool)[None, None]
        noise = torch.rand((1, 1, model.n, model.peer_count), generator=rng) if model.arm=="random2" else None
        hidden, memory, messages, visible, first, remaining, _, extra, _ = model.routed(
            obs, last, legal, noise, memory)
        route = first | extra
        assert not (route & ~visible).any()
        assert not (first & extra).any()
        assert (first.sum(-1) == visible.any(-1)).all()
        if model.arm in ("random2","sms2"):
            assert (route.sum(-1) <= 2).all()
        sent = int(route.sum())
        packets += sent
        peak_packets = max(peak_packets,sent)
        pv = prey_visible(obs)
        for label,mask in (("visible_prey",pv),("no_visible_prey",~pv)):
            groups[label]["agent_steps"] += int(mask.sum())
            groups[label]["extra_messages"] += int(extra.sum(-1).masked_select(mask).sum())
            groups[label]["eligible_agent_steps"] += int((remaining.any(-1)&mask).sum())
        actions = greedy(model.q(hidden,messages,route),legal)
        last.zero_().scatter_(-1,actions.unsqueeze(-1),1)
        reward,done,info = env.step(actions[0,0].tolist())
        score += reward
        if done:
            return dict(initial=initial,score=score,captured=info["captured"],steps=step+1,
                        bytes=packets*model.packet_size*4,max_step_bytes=peak_packets*model.packet_size*4,
                        groups=groups)
    raise RuntimeError("episode did not stop at step 50")


def aggregate(episodes, train_info):
    steps = sum(row["steps"] for row in episodes)
    groups = {}
    for label in ("visible_prey","no_visible_prey"):
        data = [row["groups"][label] for row in episodes]
        keys = tuple(data[0])
        g = {k:sum(d[k] for d in data) for k in keys}
        g["mean_extra_messages"] = g["extra_messages"]/g["agent_steps"]
        g["mean_extra_when_eligible"] = (g["extra_messages"]/g["eligible_agent_steps"]
                                         if g["eligible_agent_steps"] else None)
        groups[label] = g
    return dict(games=len(episodes),prey_caught=sum(r["captured"] for r in episodes),
                mean_return=sum(r["score"] for r in episodes)/len(episodes),
                bytes_per_team_step=sum(r["bytes"] for r in episodes)/steps,
                max_bytes_per_team_step=max(r["max_step_bytes"] for r in episodes),
                training_steps=train_info["steps"],simulated_steps=train_info["simulated_steps"],
                gate_stats=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    historical=args.root.parent/"pp-eval"
    inputs=read(historical/"inputs.json")
    worlds=inputs["worlds"]
    assert worlds == [dict(index=i,seed=82517000+i) for i in range(128)]
    old=read(historical/"result.json")
    rows={label:[] for label in ("zero","full",*ARMS)}
    for world in worlds:
        src=read(historical/f'{world["index"]:03d}.json')
        assert src["index"]==world["index"] and src["zero"]["initial"]==src["full"]["initial"]
        for label in ("zero","full"):
            rows[label].append(src[label])
    result={label:old["arms"][label] for label in ("zero","full")}
    for label in ARMS:
        folder=args.root/label
        done=read(folder/"done.json")
        config=read(folder/"config.json")
        assert config["arm"]==label and config["kind"]=="pp"
        assert config["seed"]==17 and done["steps"]==config["budget"]==500_000
        path=folder/"checkpoint.th"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==done["sha256"]
        saved=torch.load(path,map_location="cpu")
        assert saved["steps"]==done["steps"]
        model=RoutedQ(config["info"],label)
        model.load_state_dict(saved["agent"])
        model.eval()
        for i,world in enumerate(worlds):
            row=episode(model,world)
            assert row["initial"]==rows["zero"][i]["initial"]
            rows[label].append(row)
        result[label]=aggregate(rows[label],done)
        print(label,result[label],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write(args.out,dict(metrics=result,worlds=worlds,episodes=rows))


if __name__=="__main__":
    main()
