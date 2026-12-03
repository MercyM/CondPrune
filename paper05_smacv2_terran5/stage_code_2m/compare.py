"""Fit the conditional second-partner rule, then replay the locked test worlds."""
import argparse
import copy
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


def scorer(width):
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1))


class FrozenPolicy:
    def __init__(self, run, phase_checkpoint=None):
        from controllers.sms_controller import SMSMAC
        from modules.agents import REGISTRY
        from terran import BudgetSMSAgent, StepBatch
        self.batch_type = StepBatch
        self.config = json.loads((run / "config.json").read_text())
        self.args = SimpleNamespace(**self.config, n_agents=5, n_actions=11)
        self.args.device = "cpu"
        assert not self.args.obs_last_action and not self.args.use_rnn
        if phase_checkpoint is None:
            checkpoint = run / "final"
            meta = json.loads((checkpoint / "summary.json").read_text())
            assert meta["steps"] >= self.args.t_max
        else:
            checkpoint = phase_checkpoint
            meta = json.loads((checkpoint / "checkpoint.json").read_text())
            assert meta["kind"] == "stage" and meta["seed"] == self.args.seed
            assert meta["threshold"] < meta["steps"] < self.args.t_max
        self.digest = hashlib.sha256((checkpoint / "agent.th").read_bytes()).hexdigest()
        assert self.digest == meta["agent_sha256"]
        REGISTRY[self.args.agent] = BudgetSMSAgent
        self.mac = SMSMAC({"obs":{"vshape":82}}, {"agents":5}, self.args)
        self.mac.load_models(checkpoint)
        self.mac.agent.eval()
        self.mac.init_hidden(1)

    @torch.no_grad()
    def observe(self, env):
        obs = torch.as_tensor(np.asarray(env.get_obs(), dtype=np.float32))[None, None]
        avail = torch.tensor(env.get_avail_actions())[None, None]
        b = self.batch_type(obs=obs, avail_actions=avail)
        agent = self.mac.agent
        inputs = self.mac._build_inputs(b, 0)
        seen = agent.visible(obs[:,0])
        first, second = agent.routes(seen, agent.selector(inputs))
        # Official encoder consumes local observation and sender identity.
        packets = agent.msg_encoder(inputs).reshape(5,5,-1)
        candidates = (seen & ~first)[0]
        features = {}
        for receiver in range(5):
            choices = candidates[receiver].nonzero().flatten().tolist()
            if len(choices) < 2:
                continue
            sender = int(first[0,receiver].nonzero().item())
            # This row contains only the current receiver's inputs and its first reply.
            for j in choices:
                other_row = j if j < receiver else j-1
                start = self.args.ally_start + other_row * self.args.ally_width
                features[receiver,j] = torch.cat([
                    inputs[0,receiver], avail[0,0,receiver].float(),
                    torch.eye(5)[sender], packets[sender,receiver], torch.eye(5)[j],
                    obs[0,0,receiver,start:start+self.args.ally_width]])
        return b, first, second, features

    @torch.no_grad()
    def act(self, b, first, second):
        mask = first | second
        p = self.mac.forward(b, 0, self.args.t_max, test_mode=True, msg_mask_agent=mask.float())
        actions = p.argmax(-1)[0]
        assert torch.equal(self.mac.msg_count.bool(), mask)
        assert b["avail_actions"][0,0,range(5),actions].all()
        return actions.tolist()


def collect(policy, env, rng, path):
    records = []
    steps = 0
    for ep in range(4096):
        env.reset()
        trigger = rng.randrange(env.get_env_info()["episode_limit"])
        example = None
        for t in range(env.get_env_info()["episode_limit"]):
            b, first, second, features = policy.observe(env)
            if example is None and t >= trigger and features:
                receivers = sorted(set(i for i,j in features))
                i = rng.choice(receivers)
                candidates = sorted(j for r,j in features if r == i)
                j = rng.choice(candidates)
                second[0,i].zero_()
                second[0,i,j] = True
                example = dict(episode=ep, step=t, receiver=i, partner=j, probability=1/len(candidates),
                               feature=features[i,j].tolist(), team_return=0.0)
            reward, done, _ = env.step(policy.act(b, first, second))
            steps += 1
            if example is not None:
                example["team_return"] += float(reward)
            if done:
                break
        if example is not None:
            records.append(example)
    with gzip.open(path/"interventions.jsonl.gz", "wt") as f:
        for row in records:
            f.write(json.dumps(row)+"\n")
    return records, steps


def fit(records, seed, path, actor_hash, steps):
    def tensors(rows):
        x = torch.tensor([r["feature"] for r in rows])
        y = torch.tensor([r["team_return"] for r in rows])
        w = torch.tensor([1/r["probability"] for r in rows])
        return x, y, w
    train, dev = [], []
    for r in records:
        bucket = int.from_bytes(hashlib.sha256(f'{seed}/{r["episode"]}'.encode()).digest()[:4],"little")
        (dev if bucket % 5 == 0 else train).append(r)
    if not train or not dev:
        raise RuntimeError("Insufficient eligible intervention episodes for the fixed train/dev split")
    x,y,w = tensors(train)
    vx,vy,vw = tensors(dev)
    torch.manual_seed(seed)
    net = scorer(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    best, best_state = float("inf"), None
    for _ in range(40):
        for ids in torch.randperm(len(train)).split(128):
            loss = ((net(x[ids]).flatten()-y[ids]).square()*w[ids]).sum()/w[ids].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = float(((net(vx).flatten()-vy).square()*vw).sum()/vw.sum())
        if err < best:
            best, best_state = err, copy.deepcopy(net.state_dict())
    if best_state is None:
        raise ValueError("Selector development loss is not finite")
    torch.save(dict(width=x.shape[1], weights=best_state, actor=actor_hash), path/"router.th")
    (path/"fit.json").write_text(json.dumps(dict(seed=seed, total_episodes=4096, env_steps=steps,
        eligible=len(records), train=len(train), dev=len(dev), dev_weighted_mse=best), indent=2))


def evaluate(policy, router, scenario, arm):
    from terran import make_env
    seed = scenario["sc2_seed"]
    assert seed % 1000 == 0
    env = make_env(**dict(policy.args.env_args, seed=seed//1000))
    reset = copy.deepcopy(scenario["reset_config"])
    for key in ("ally_start_positions", "enemy_start_positions"):
        reset[key]["item"] = np.asarray(reset[key]["item"])
    try:
        env.env.reset(reset)
        initial = np.asarray(env.get_state(),dtype="<f4")
        initial_hash = hashlib.sha256(initial.tobytes()).hexdigest()
        trace = []
        total = 0.0
        for t in range(env.env.episode_limit):
            b, first, sms, features = policy.observe(env)
            p05 = sms.clone()
            for i in sorted(set(r for r,j in features)):
                choices = sorted(j for r,j in features if i == r)
                values = router(torch.stack([features[i,j] for j in choices])).flatten()
                tied = [j for j,v in zip(choices,values) if v == values.max()]
                old = int(sms[0,i].nonzero().item())
                j = old if old in tied else tied[0]
                p05[0,i].zero_()
                p05[0,i,j] = True
            sms_actions = policy.act(b,first,sms)
            p05_actions = policy.act(b,first,p05)
            assert torch.equal(sms.sum(-1),p05.sum(-1))
            actions = sms_actions if arm=="sms" else p05_actions
            state_hash = hashlib.sha256(np.asarray(env.get_state(),dtype="<f4").tobytes()).hexdigest()
            reward, done, info = env.step(actions)
            total += float(reward)
            row = dict(step=t, state_hash=state_hash, sms_actions=sms_actions, p05_actions=p05_actions,
                       receivers_with_choice=sorted(set(i for i,j in features)),
                       first=first[0].nonzero().tolist(), sms_second=sms[0].nonzero().tolist(),
                       p05_second=p05[0].nonzero().tolist(), payload_bytes=int((first|sms).sum())*32,
                       available=b["avail_actions"][0,0].tolist(), role=b["obs"][0,0,:,-3:].tolist(),
                       reward=float(reward))
            trace.append(row)
            if done:
                break
        assert done
        return dict(index=scenario["index"], arm=arm, initial_hash=initial_hash, team_return=total,
                    won=bool(info.get("battle_won",False)), trace=trace)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit","evaluate"])
    for key in ("sms","run","work","manifest"):
        p.add_argument(key, type=Path)
    p.add_argument("--phase-checkpoint", type=Path, help="Verified intermediate actor snapshot")
    a = p.parse_args()
    sys.path.insert(0, str(a.sms.resolve()/"src"))
    from absl import flags
    from terran import make_env
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["paper05"])
    torch.set_num_threads(1)
    policy = FrozenPolicy(a.run, a.phase_checkpoint)
    seed = policy.args.seed
    if a.stage=="fit":
        a.work.mkdir(parents=True,exist_ok=True)
        stamp = a.work/"actor.sha256"
        if stamp.exists() and stamp.read_text() != policy.digest:
            raise ValueError("The output directory belongs to a different final actor")
        stamp.write_text(policy.digest)
        started = time.monotonic()
        env = make_env(**dict(policy.args.env_args,seed=1000+seed))
        try:
            records, steps = collect(policy, env, random.Random(2000+seed), a.work)
        finally:
            env.close()
        fit(records,seed,a.work,policy.digest,steps)
        (a.work/"fit_seconds.txt").write_text(str(time.monotonic()-started))
    else:
        saved = torch.load(a.work/"router.th", map_location="cpu")
        assert saved["actor"] == policy.digest
        router = scorer(saved["width"]).eval()
        router.load_state_dict(saved["weights"])
        assert hashlib.sha256(a.manifest.read_bytes()).hexdigest()=="5fb3844d651b3678958b11dc054d1039de099ce27d15cb0cebd0ef71835c9b85"
        worlds = json.loads(a.manifest.read_bytes())["scenarios"]
        wins = {"sms":0,"p05":0}
        tmp = a.work/"paired.jsonl.gz.partial"
        with torch.no_grad(), gzip.open(tmp,"wt") as f:
            for world in worlds:
                rows = [evaluate(policy,router,world,arm) for arm in wins]
                assert rows[0]["initial_hash"] == rows[1]["initial_hash"]
                for r in rows:
                    wins[r["arm"]] += int(r["won"])
                    f.write(json.dumps(r)+"\n")
        tmp.replace(a.work/"paired.jsonl.gz")
        (a.work/"scores.json").write_text(json.dumps(dict(n=len(worlds),wins=wins),indent=2))


if __name__ == "__main__":
    main()
