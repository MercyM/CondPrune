"""Locked PP evaluation with zeroed/shuffled signals and visible-receiver swaps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from baselines import RecurrentQ, greedy
from evaluate import episode
import evaluate_homogeneous_signal as common
from pp_routing import RoutedQ
from predator_prey import PredatorPrey
from train import read, write


class SignalControl(RoutedQ):
    def signal(self, hidden):
        value = super().signal(hidden)
        if self.mode == "zero":
            return torch.zeros_like(value)
        if self.mode == "shuffle":
            return value[..., self.permutation]
        return value


def init(model):
    global gate
    gate = model
    common.init_worker(model)


@torch.no_grad()
def interventions(world):
    env, last = common.reset(world)
    memory = None
    gate.mode = "original"
    for step in range(env.episode_limit):
        obs, legal, h, memory, _, _, remaining, _, q = common.decision(env, last, memory)
        seen = common.prey_visible(obs)[0, 0]
        signal = gate.signal(h)[0, 0]
        options = []
        for i in seen.nonzero().flatten().tolist():
            peers = gate.peers[i, remaining[0, 0, i]].tolist()
            pairs = [(j, k) for j in peers for k in peers
                     if not seen[j] and seen[k] and signal[j]>signal[k]]
            if pairs:
                # Within this state use the contrast nearest the recorded
                # sender-group means, after imposing actual sight and order.
                j, k = min(pairs, key=lambda pair: abs(signal[pair[0]]-.645)+abs(signal[pair[1]]-.519))
                options.append((step, i, j, k))
        for case in options:
            yield case
        if common.advance(env, last, greedy(q, legal))[1]:
            return


@torch.no_grad()
def paired(world):
    stats = {}
    for mode in ("original", "zero", "shuffle"):
        gate.mode = mode
        env, last = common.reset(world)
        stamp = common.fingerprint(env)
        rng = np.random.default_rng(world["seed"] + 62_017)
        # Draw a fresh global reassignment each frame and keep the real sender
        # full packet unchanged. This affects only the delivered FP16 value.
        permutations = [rng.permutation(6).tolist() for _ in range(env.episode_limit)]
        memory = None
        score = packets = 0
        for t, permutation in enumerate(permutations):
            gate.permutation = permutation
            _, legal, _, memory, _, _, _, route, q = common.decision(env, last, memory)
            packets += int(route.sum())
            r, done, info = common.advance(env, last, greedy(q, legal))
            score += r
            if done:
                stats[mode] = dict(initial=stamp, score=score, steps=t+1, captured=info["captured"],
                                   won=info["battle_won"], bytes=(t+1)*60+32*packets)
                break
    gate.mode = "original"
    return dict(world=world["index"], stats=stats, contrast=list(interventions(world)))


def case_order(worlds, trials):
    rng = random.Random(17529)
    turns = list(range(len(worlds)))
    rng.shuffle(turns)
    queues = [t["contrast"].copy() for t in trials]
    for queue in queues:
        rng.shuffle(queue)
    out = []
    while len(out)<100 and any(queues):
        for i in turns:
            if queues[i]:
                out.append((worlds[i], *queues[i].pop(), True))
                if len(out)==100:
                    break
    return out


def summarize(arms, rows):
    results = {}
    for arm in arms:
        data = [r[arm] for r in rows]
        results[arm] = dict(captured=sum(r["captured"] for r in data), won=sum(r["won"] for r in data),
                            mean_return=sum(r["score"] for r in data)/len(data),
                            bytes_per_team_step=sum(r["bytes"] for r in data)/sum(r["steps"] for r in data),
                            games=len(data))
    return results


def load_model(folder, constructor):
    cfg = read(folder/"config.json")
    done = read(folder/"done.json")
    path = folder/"checkpoint.th"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==done["sha256"]
    model = constructor(cfg["info"]).eval()
    model.load_state_dict(torch.load(path, map_location="cpu")["agent"])
    return model, cfg, done


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("signal_run",type=Path)
    p.add_argument("--upper-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    worlds=read(a.original/"inputs.json")["worlds"]
    assert len(worlds)==128
    if a.upper_only:
        model, cfg, done = load_model(a.root/"full800",lambda info: RecurrentQ(info, True, False))
        train = cfg["warm_source"]
        assert done["steps"]==300000 and train["sha256"]==read(a.original/"inputs.json")["trains"]["full"]["sha256"]
        out=a.root/"upper"
        out.mkdir(exist_ok=True)
        rows=[]
        for w in worlds:
            record=episode(PredatorPrey(17),"pp",w,model)
            old=read(a.original/f"{w['index']:03}.json")
            assert record["initial"]==old["full"]["initial"]
            rows.append({"full800": record})
            write(out/f"{w['index']:03}.json",record)
        write(out/"result.json",dict(arms=summarize(("full800",),rows),train=done,source=train))
        return
    model, _, done=load_model(a.signal_run/"signaling_gate",lambda info: SignalControl(info,"signaling_gate","global"))
    check=read(a.signal_run/"paired/result.json")
    assert done["sha256"]==check["train"]["sha256"]
    threshold=check["calibration"]["measurements"][-1]["threshold"]
    model.gate_threshold=0. if threshold==0 else float(threshold)
    model.mode="original"
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(model,)) as pool:
        outcomes=list(pool.map(paired,worlds))
        pairs=list(pool.map(common.swap,case_order(worlds,outcomes)))
    out=a.root/"signal_audit"
    out.mkdir(exist_ok=True)
    for w, row in zip(worlds,outcomes):
        old=read(a.signal_run/"paired"/f"{w['index']:03}.json")["signaling_gate"]
        assert all(v["initial"]==old["initial"] for v in row["stats"].values())
        assert all(row["stats"]["original"][k]==old[k] for k in ("score","bytes","captured","steps"))
        write(out/f"{w['index']:03}.json",row["stats"])
    write(out/"swaps.json",pairs)
    write(out/"result.json",dict(arms=summarize(("original","zero","shuffle"),[x["stats"] for x in outcomes]),
                                 source=done, swaps=common.summarize_swaps(pairs),
                                 available=sum(len(x["contrast"]) for x in outcomes),
                                 mean_high=float(np.mean([x["high_signal"] for x in pairs])) if pairs else None,
                                 mean_low=float(np.mean([x["low_signal"] for x in pairs])) if pairs else None))


if __name__=="__main__":
    main()
