"""Train a second-partner selector on action and return differences from exact SMACv2 replays."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from compare import FrozenPolicy, scorer
from matched_compare import decide, write
from short_action import load_router


OUT = Path("paired_partners_v1")
WORKERS = 12
STAGES = (64, 128, 256)
TEST = 64
MARGIN = .20


def environment(policy, seed):
    from terran import make_env
    return make_env(**dict(policy.args.env_args, seed=seed))


def fingerprint(env):
    digest = hashlib.sha256()
    for value in (env.get_state(), env.get_obs(), env.get_avail_actions()):
        digest.update(np.asarray(value, dtype="<f4").tobytes())
    # The simulator's raw units include cooldowns and other quantities outside
    # the training state representation. Reset may change absolute unit tags.
    for collection in (env.env.agents, env.env.enemies):
        for _, u in sorted(collection.items()):
            digest.update(np.asarray([u.unit_type, u.health, u.shield,
                                      u.pos.x, u.pos.y, u.weapon_cooldown], dtype="<f4").tobytes())
    return digest.hexdigest()


def swap(second, receiver, candidate):
    mask = second.clone()
    mask[0, receiver].zero_()
    mask[0, receiver, candidate] = True
    return mask


def choice_rows(policy, batch, first, second, features, actions):
    rows = []
    for (i, j), candidate_features in sorted(features.items()):
        anchor = int(second[0, i].nonzero().item())
        if j == anchor:
            continue
        candidate_actions = policy.act(batch, first, swap(second, i, j))
        assert all(a == b for k, (a, b) in enumerate(zip(actions, candidate_actions)) if k != i)
        rows.append(dict(receiver=i, candidate=j, anchor=anchor, candidate_x=candidate_features.tolist(),
                         anchor_x=features[i, anchor].tolist(), anchor_action=actions[i],
                         candidate_action=candidate_actions[i], alternate_actions=candidate_actions))
    return rows


def rollout(policy, router, env, intervention=None, rng=None, selector=None):
    env.reset()
    trajectory, incidental, consequential = [], [], []
    packets = switches = moves = 0
    horizon = env.get_env_info()["episode_limit"]
    initial = fingerprint(env)
    for t in range(horizon):
        batch, first, original, features = policy.observe(env)
        second = decide(router, original, features)
        anchor_actions = policy.act(batch, first, second)
        actions = anchor_actions
        if rng is not None and features and t % 2 == 0:
            for row in choice_rows(policy, batch, first, second, features, anchor_actions):
                row["step"] = t
                if row["anchor_action"] == row["candidate_action"]:
                    incidental.append(row)
                else:
                    consequential.append(row)
        if intervention is not None and intervention["step"] == t:
            assert int(second[0, intervention["receiver"]].nonzero().item()) == intervention["anchor"]
            assert torch.equal(second.sum(-1), swap(second, intervention["receiver"], intervention["candidate"]).sum(-1))
            second = swap(second, intervention["receiver"], intervention["candidate"])
            actions = policy.act(batch, first, second)
            assert actions == intervention["alternate_actions"]
        if selector is not None and features:
            second = select(selector, second, features)
            assert torch.equal(second.sum(-1), original.sum(-1))
            actions = policy.act(batch, first, second)
            switches += int((second != decide(router, original, features)).any(-1).sum())
            moves += sum(a != b for a, b in zip(actions, anchor_actions))
        state = fingerprint(env)
        packets += int((first | second).sum())
        reward, done, info = env.step(actions)
        trajectory.append((state, actions, float(reward)))
        if done:
            break
    if not done or "battle_won" not in info:
        raise RuntimeError("SC2 ended without a valid result")
    result = dict(initial=initial, won=bool(info["battle_won"]), score=sum(r[2] for r in trajectory),
                  steps=len(trajectory), bytes=packets*32, switches=switches, actions_changed=moves)
    if rng is None:
        return result, trajectory
    rows = rng.sample(consequential, min(1, len(consequential)))
    rows += rng.sample(incidental, min(4, len(incidental)))
    return result, trajectory, rows, len(consequential), len(incidental)


def collect(policy, shard):
    router = load_router(policy, "sms")
    for world in range(shard, STAGES[-1], WORKERS):
        dest = OUT / f"train_{world:03}.json"
        if dest.exists():
            continue
        seed = 140000 + world
        env = environment(policy, seed)
        try:
            base, timeline, rows, consequential, incidental = rollout(
                policy, router, env, rng=random.Random(seed))
        finally:
            env.close()
        steps = base["steps"]
        for row in rows:
            different = row["candidate_action"] != row["anchor_action"]
            # Identical joint action under the frozen controller entails an
            # identical continuation. Independently verify a subset of such labels.
            if different or (world % 16 == 0 and row is rows[-1]):
                env = environment(policy, seed)
                try:
                    other, alternate = rollout(policy, router, env, intervention=row)
                finally:
                    env.close()
                t = row["step"]
                assert timeline[:t] == alternate[:t] and timeline[t][0] == alternate[t][0]
                if not different:
                    assert timeline == alternate and base["won"] == other["won"]
                steps += other["steps"]
            else:
                other = base
            row.update(delta=other["score"]-base["score"], anchor_won=base["won"],
                       candidate_won=other["won"], replayed=other is not base,
                       state_hash=timeline[row["step"]][0])
        write(dest, dict(world=world, steps=steps, base=base, rows=rows,
                         available_changing=consequential, available_same=incidental))


def fit(policy):
    data = [json.loads((OUT/f"train_{i:03}.json").read_text()) for i in range(STAGES[-1])]
    meta = {}
    for n in STAGES:
        rows = [r for case in data[:n] for r in case["rows"]]
        a = torch.tensor([r["anchor_x"] for r in rows])
        b = torch.tensor([r["candidate_x"] for r in rows])
        delta = torch.tensor([r["delta"] for r in rows])
        torch.manual_seed(1725)
        model = scorer(a.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005)
        for _ in range(36):
            for i in torch.randperm(len(rows)).split(64):
                prediction = (model(b[i])-model(a[i])).flatten()
                loss = torch.nn.functional.smooth_l1_loss(prediction, delta[i], beta=.25)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        torch.save(dict(weights=model.state_dict(), actor=policy.digest), OUT/f"selector_{n}.th")
        meta[n] = dict(env_steps=sum(c["steps"] for c in data[:n]), pairs=len(rows),
                       changed=sum(r["candidate_action"] != r["anchor_action"] for r in rows),
                       positive=sum(r["delta"]>1e-6 for r in rows),
                       negative=sum(r["delta"]< -1e-6 for r in rows),
                       win_to_loss=sum(r["anchor_won"] and not r["candidate_won"] for r in rows),
                       loss_to_win=sum(not r["anchor_won"] and r["candidate_won"] for r in rows),
                       exact_replays=sum(r["replayed"] for r in rows),
                       available_changing=sum(c["available_changing"] for c in data[:n]),
                       available_same=sum(c["available_same"] for c in data[:n]))
    write(OUT/"training.json", meta)


def select(model, reference, features):
    keys = sorted(features)
    scores = dict(zip(keys, model(torch.stack([features[k] for k in keys])).flatten().tolist()))
    second = reference.clone()
    for i in sorted({i for i,j in keys}):
        anchor = int(reference[0, i].nonzero().item())
        best = max((k for k in keys if k[0]==i), key=scores.get)
        if scores[best] > scores[i,anchor] + MARGIN:
            second[0,i].zero_()
            second[0,i,best[1]] = True
    return second


def evaluate(policy, shard):
    sms = load_router(policy, "sms")
    arms = {"sms": (sms, None), "old05": (load_router(policy, "p05"), None)}
    for n in STAGES:
        checkpoint = torch.load(OUT/f"selector_{n}.th", map_location="cpu")
        assert checkpoint["actor"] == policy.digest
        net = scorer(124)
        net.load_state_dict(checkpoint["weights"])
        arms[str(n)] = (sms, net.eval())
    for world in range(shard, TEST, WORKERS):
        dest = OUT/f"test_{world:03}.json"
        if dest.exists():
            continue
        pair = {}
        for name, (router, net) in arms.items():
            env = environment(policy, 150000+world)
            try:
                pair[name], _ = rollout(policy, router, env, selector=net)
            finally:
                env.close()
        assert len({r["initial"] for r in pair.values()}) == 1
        write(dest, pair)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all","collect","evaluate","fit"))
    parser.add_argument("shard", type=int, nargs="?", default=0)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode == "all":
        def work(shard, mode):
            with (OUT/f"{mode}_{shard}.log").open("ab") as log:
                subprocess.run([sys.executable, "-u", __file__, mode, str(shard)],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(lambda i: work(i,"collect"), range(WORKERS)))
            work(0, "fit")
            list(pool.map(lambda i: work(i,"evaluate"), range(WORKERS)))
        return
    sys.path.insert(0, str(Path("sms/src").resolve()))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["paired_partners"])
    torch.set_num_threads(1)
    policy = FrozenPolicy(Path("backbone"))
    with torch.set_grad_enabled(args.mode=="fit"):
        if args.mode == "fit":
            fit(policy)
        elif args.mode == "collect":
            collect(policy, args.shard)
        else:
            evaluate(policy, args.shard)


if __name__ == "__main__":
    main()
