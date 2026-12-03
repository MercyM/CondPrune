"""Short, equal-step SMACv2 actor updates with a frozen second-partner selector."""
import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from compare import FrozenPolicy, scorer
from matched_compare import decide, write


BATCH = 512
POINTS = (0, 2048, 4096, 6144)
ARMS = ("sms", "plain", "p05")
WORLDS = 48
OUT = Path("short_action_v1")


class ActionUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(127, 64), nn.Tanh(), nn.Linear(64, 11))
        self.value = nn.Sequential(nn.Linear(127, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def scores(self, x, without_second, base, available, arm):
        adjustment = self.actor(x)
        if arm != "plain":
            adjustment = adjustment - self.actor(without_second)
        return (base + adjustment).masked_fill(~available, -1e9)


def load_router(policy, arm):
    folder = "sms" if arm == "sms" else "p05"
    ck = torch.load(Path("paired") / folder / "router.th", map_location="cpu")
    assert ck["actor"] == policy.digest
    net = scorer(ck["width"])
    net.load_state_dict(ck["weights"])
    return net.eval()


@torch.no_grad()
def observe(policy, router, env, check=False):
    b, first, original, features = policy.observe(env)
    second = decide(router, original, features)
    assert torch.equal(second.sum(-1), original.sum(-1))
    mask = first | second
    agent = policy.mac.agent
    inp = policy.mac._build_inputs(b, 0)
    packets = agent.msg_encoder(inp).reshape(1, 5, 5, 8).transpose(1, 2)
    x = torch.cat([inp, agent.msg_rec(packets, mask)], -1)[0]
    without_second = torch.cat([inp, agent.msg_rec(packets, first)], -1)[0]
    base = agent.policy(x)
    avail = b["avail_actions"][0, 0].bool()
    if check:
        assert base.masked_fill(~avail, -1e9).argmax(-1).tolist() == policy.act(b, first, second)
    return x, without_second, base, avail, int(mask.sum()) * 32


def train(policy, arm):
    from terran import make_env
    router = load_router(policy, arm)
    torch.manual_seed(1719)
    net = ActionUpdate()
    opt = torch.optim.Adam(net.parameters(), lr=0.0005)
    ck = OUT / arm
    ck.mkdir(exist_ok=True)
    torch.save(net.state_dict(), ck / "0.th")
    env = make_env(**dict(policy.args.env_args, seed=7201))
    history = []
    try:
        env.reset()
        state = observe(policy, router, env, check=True)
        episode_return = 0.
        for start in range(0, POINTS[-1], BATCH):
            rows, rewards, terminals, values, chosen, old_probs = [], [], [], [], [], []
            games = []
            with torch.no_grad():
                for _ in range(BATCH):
                    x, x1, base, avail, _ = state
                    prob = torch.distributions.Categorical(logits=net.scores(x, x1, base, avail, arm))
                    act = prob.sample()
                    rows.append(state[:4])
                    values.append(net.value(x).flatten())
                    chosen.append(act)
                    old_probs.append(prob.log_prob(act))
                    reward, done, info = env.step(act.tolist())
                    rewards.append(float(reward))
                    terminals.append(done)
                    episode_return += reward
                    if done:
                        games.append([float(episode_return), bool(info.get("battle_won", False))])
                        env.reset()
                        episode_return = 0.
                    state = observe(policy, router, env)
                following = net.value(state[0]).flatten()
                adv = torch.zeros_like(following)
                advantages = []
                for t in reversed(range(BATCH)):
                    cont = 0. if terminals[t] else 1.
                    td = rewards[t] + .99 * cont * following - values[t]
                    adv = td + .99 * .95 * cont * adv
                    advantages.append(adv)
                    following = values[t]
                advantage = torch.stack(advantages[::-1]).flatten()
                returns = advantage + torch.stack(values).flatten()
                x, x1, base, avail = [torch.cat(items) for items in zip(*rows)]
                live = avail.sum(-1) > 1
                ids = live.nonzero().flatten()
                normalized = (advantage - advantage[live].mean()) / (advantage[live].std() + 1e-6)
                act = torch.stack(chosen).flatten()
                old = torch.stack(old_probs).flatten()
            for _ in range(3):
                for idx in ids[torch.randperm(len(ids))].split(256):
                    logits = net.scores(x[idx], x1[idx], base[idx], avail[idx], arm)
                    prob = torch.distributions.Categorical(logits=logits)
                    ratio = (prob.log_prob(act[idx]) - old[idx]).exp()
                    a = normalized[idx]
                    policy_loss = -torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a).mean()
                    value_loss = nn.functional.smooth_l1_loss(net.value(x[idx]).flatten(), returns[idx])
                    loss = policy_loss + .5 * value_loss - .005 * prob.entropy().mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), .5)
                    opt.step()
            steps = start + BATCH
            history.append(dict(steps=steps, games=games, active_samples=len(ids)))
            if steps in POINTS:
                torch.save(net.state_dict(), ck / f"{steps}.th")
            write(ck / "training.json", history)
    finally:
        env.close()


@torch.no_grad()
def evaluate(policy, shard, confirm=False):
    from terran import make_env
    arms = {}
    for arm in (("sms", "p05") if confirm else ARMS):
        router = load_router(policy, arm)
        for steps in ((0, 4096) if confirm else POINTS):
            if arm == "plain" and steps == 0:
                continue  # exactly the same router and zero correction as p05/0
            model = ActionUpdate()
            model.load_state_dict(torch.load(OUT / arm / f"{steps}.th", map_location="cpu"))
            arms[arm, steps] = (router, model.eval())
    prefix = "confirm" if confirm else "eval"
    for world in range(shard, 64 if confirm else WORLDS, 8):
        target = OUT / f"{prefix}_{world:03}.json"
        if target.exists():
            continue
        result = {}
        for (arm, steps), (router, net) in arms.items():
            seed = (130000 if confirm else 120000) + world
            env = make_env(**dict(policy.args.env_args, seed=seed))
            try:
                env.reset()
                initial = hashlib.sha256(np.asarray(env.get_state(),dtype="<f4").tobytes()).hexdigest()
                score, size = 0., 0
                for t in range(env.get_env_info()["episode_limit"]):
                    x, x1, base, avail, payload = observe(policy, router, env, check=(t==0))
                    action = net.scores(x, x1, base, avail, arm).argmax(-1)
                    reward, done, info = env.step(action.tolist())
                    score += reward
                    size += payload
                    if done:
                        break
                assert done
                result[f"{arm}_{steps}"] = dict(initial=initial, won=bool(info.get("battle_won", False)),
                                                score=float(score), steps=t+1, bytes=size)
            finally:
                env.close()
        if not confirm:
            result["plain_0"] = result["p05_0"]
        assert len({row["initial"] for row in result.values()}) == 1
        write(target, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all","train","eval","confirm","confirm-all"))
    parser.add_argument("which", nargs="?")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode in ("all", "confirm-all"):
        def work(job):
            mode, key = job
            with (OUT / f"{mode}_{key}.log").open("a") as f:
                subprocess.run([sys.executable, __file__, mode, str(key)], stdout=f,
                               stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(8) as pool:
            if args.mode=="all":
                list(pool.map(work, [("train", k) for k in ARMS if not (OUT/k/"6144.th").exists()]))
            stage = "eval" if args.mode=="all" else "confirm"
            list(pool.map(work, [(stage, i) for i in range(8)]))
        return
    sys.path.insert(0, str(Path("sms/src").resolve()))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["short"])
    torch.set_num_threads(1)
    policy = FrozenPolicy(Path("backbone"))
    if args.mode == "train":
        train(policy, args.which)
    else:
        evaluate(policy, int(args.which), confirm=(args.mode=="confirm"))


if __name__ == "__main__":
    main()
