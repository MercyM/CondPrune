"""Exact Hallway evaluation and a held-out, equal-degree partner intervention."""
import argparse
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


class Policy:
    def __init__(self, run):
        from modules.agents.sms_agent import SMSAgent
        from envs.hallway import HallwayEnv
        self.config = json.loads((run / "config.json").read_text())
        args = SimpleNamespace(**self.config, n_agents=4, n_actions=3)
        assert not args.use_rnn and not args.obs_last_action and args.obs_agent_id
        self.agent = SMSAgent(6, args, {"obs": {"vshape": 2}}).eval()
        self.checkpoint = run / "final" / "agent.th"
        self.agent.load_state_dict(torch.load(self.checkpoint, map_location="cpu"))
        self.env = HallwayEnv(**args.env_args)
        self.steps = int((run / "final" / "steps.txt").read_text())

    def reset_state(self, state, t):
        self.env.reset()
        self.env.state_n[:] = state
        self.env._episode_steps = t

    @lru_cache(None)
    def inputs(self, state):
        self.reset_state(state, 0)
        obs = torch.tensor(np.asarray(self.env.get_obs()), dtype=torch.float32)[None]
        inputs = torch.cat((obs, torch.eye(4)[None]), dim=2)
        scores = self.agent.selector(inputs)[0].tolist()
        payload = self.agent.msg_encoder(inputs).reshape(4, 4, -1)
        return obs, inputs, scores, payload

    def choices(self, state, i):
        # First partner is the same fixed cyclic neighbour for both methods.
        first = (i + 1) % 4
        others = sorted(set(range(4)) - {i, first})
        obs, _, scores, payload = self.inputs(state)
        sms = max(others, key=lambda j: scores[i][j])
        # Receiver can construct this key before requesting the second message.
        key = (i, tuple(obs[0, i].tolist()), tuple(payload[first, i].tolist()))
        return first, others, sms, key

    @lru_cache(None)
    def forward(self, state, mode, second=()):
        obs, inputs, _, _ = self.inputs(state)
        mask = None
        if mode == "budget":
            mask = torch.zeros(1, 4, 4)
            for i, j in enumerate(second):
                assert j not in (i, (i+1) % 4)
                mask[0, i, [(i+1) % 4, j]] = 1
        logits, _, counted = self.agent(inputs, {"obs": obs[:, None]}, 0,
                                         test_mode=True, message_selector_on=mode == "sms",
                                         msg_mask_agent=mask)
        delivered = mask if counted is None else counted
        assert delivered is not None and not delivered[0].diag().any()
        edges = tuple(tuple(row.nonzero().flatten().tolist()) for row in delivered[0])
        return tuple(logits.argmax(-1)[0].tolist()), edges

    @lru_cache(None)
    def step(self, state, t, actions):
        self.reset_state(state, t)
        reward, done, _ = self.env.step(actions)
        return tuple(map(int, self.env.state_n)), int(reward), bool(done)

    def seconds(self, state, router=None):
        result = []
        for i in range(4):
            _, _, sms, key = self.choices(state, i)
            result.append(router.get(key, sms) if router else sms)
        return tuple(result)

    @lru_cache(None)
    def branch_return(self, state, remaining, second):
        actions, _ = self.forward(state, "budget", second)
        nxt, reward, done = self.step(state, self.env.episode_limit - remaining, actions)
        if done:
            return reward
        return reward + self.branch_return(nxt, remaining-1, self.seconds(nxt))

    def fit(self, train):
        # Equal weight per training start. Intervene on just one receiver at t=0.
        # Beyond the intervention both potential outcomes follow frozen SMS-budget.
        sums = defaultdict(list)
        labels = []
        for state in train:
            base = self.seconds(state)
            for i in range(4):
                _, candidates, sms, key = self.choices(state, i)
                outcomes = []
                for candidate in candidates:
                    alt = list(base)
                    alt[i] = candidate
                    outcomes.append(self.branch_return(state, self.env.episode_limit, tuple(alt)))
                sums[key].append(outcomes[1] - outcomes[0])
                labels.append(dict(state=state, receiver=i, candidates=candidates, returns=outcomes))
        router = {}
        for state in train:
            for i in range(4):
                _, candidates, sms, key = self.choices(state, i)
                diff = sum(sums[key])
                router[key] = candidates[1] if diff > 0 else candidates[0] if diff < 0 else sms
        return router, labels

    def episode(self, start, mode, router=None):
        state = start
        trajectory = []
        total = 0
        for t in range(self.env.episode_limit):
            base = self.seconds(state) if mode == "budget" else ()
            # Test exactly the first-decision intervention used by the estimator.
            second = self.seconds(state, router) if router and t == 0 else base
            actions, edges = self.forward(state, mode, second)
            ref, _ = self.forward(state, mode, base)
            nxt, reward, done = self.step(state, t, actions)
            trajectory.append(dict(state=state, edges=edges, actions=actions, reward=reward,
                                   second=second, sms_second=base, sms_actions=ref))
            total += reward
            if done:
                break
            state = nxt
        messages = sum(len(row) for step in trajectory for row in step["edges"])
        return dict(start=start, steps=len(trajectory), reward=total, messages=messages,
                    payload_bytes=messages * self.agent.args.msg_dim * next(self.agent.parameters()).element_size(),
                    trajectory=trajectory)


def summarize(rows):
    count = len(rows)
    steps = sum(r["steps"] for r in rows)
    msgs = sum(r["messages"] for r in rows)
    size = sum(r["payload_bytes"] for r in rows)
    return dict(n=count, wins=sum(r["reward"] for r in rows),
                mean_return=sum(r["reward"] for r in rows)/count, total_steps=steps,
                total_messages=msgs, total_bytes=size, messages_per_step=msgs/steps,
                bytes_per_step=size/steps, bytes_per_episode=size/count)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for name in ("checkout", "sms", "fullcomm", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    sys.path.insert(0, str(a.checkout.resolve() / "src"))
    torch.set_num_threads(1)
    sms, full = Policy(a.sms), Policy(a.fullcomm)
    assert sms.steps >= sms.config["start_msg_select_timestep"]
    worlds = list(itertools.product(range(1,3), range(1,3), range(1,4), range(1,4)))
    # Fixed before inspecting weights/outcomes. Both arms see identical held-out starts.
    order = sorted(worlds, key=lambda s: hashlib.sha256(bytes(s)).digest())
    train, test = order[12:], order[:12]
    arms = {"sms": [sms.episode(s, "sms") for s in worlds],
            "fullcomm": [full.episode(s, "fullcomm") for s in worlds]}
    router, labels = sms.fit(train)
    arms["sms_budget"] = [sms.episode(s, "budget") for s in test]
    arms["p05_budget"] = [sms.episode(s, "budget", router) for s in test]
    paired = []
    interventions = []
    for a0, a1 in zip(arms["sms_budget"], arms["p05_budget"]):
        s0, s1 = a0["trajectory"][0], a1["trajectory"][0]
        assert a0["start"] == a1["start"]
        assert all(row["messages"] == 8 * row["steps"] for row in (a0, a1))
        state = a0["start"]
        for i, (old, new) in enumerate(zip(s0["second"], s1["second"])):
            first, candidates, _, key = sms.choices(state, i)
            values = {}
            for candidate in candidates:
                override = list(s0["second"])
                override[i] = candidate
                values[candidate] = sms.branch_return(state, sms.env.episode_limit, tuple(override))
            interventions.append(dict(start=state, receiver=i, first=first, candidates=candidates,
                                      local_obs=key[1], first_payload=key[2], sms=old, p05=new,
                                      returns=values, delta=values[new]-values[old]))
        paired.append(dict(start=a0["start"], changed_receivers=sum(x != y for x,y in zip(s0["second"], s1["second"])),
                           changed_actions=sum(x != y for x,y in zip(s0["actions"], s1["actions"])),
                           return_delta=a1["reward"]-a0["reward"], byte_delta=a1["payload_bytes"]-a0["payload_bytes"]))
    summary = dict(training_steps=dict(sms=sms.steps, fullcomm=full.steps),
                   actor_sha256={k:hashlib.sha256(v.checkpoint.read_bytes()).hexdigest()
                                 for k,v in (("sms",sms),("fullcomm",full))},
                   metrics={k:summarize(v) for k,v in arms.items()}, paired=paired,
                   fit_non_tie_labels=sum(row["returns"][0]!=row["returns"][1] for row in labels),
                   heldout_covered=sum(sms.choices(s,i)[3] in router for s in test for i in range(4)))
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out/"summary.json", summary)
    write(a.out/"episodes.json", arms)
    write(a.out/"fit.json", dict(train=train,test=test,labels=labels))
    write(a.out/"heldout_interventions.json", interventions)
    from verify import verify
    verify(a.checkout, a.sms, a.fullcomm, a.out)
    from report import write_report
    write_report(a.out, summary, interventions, sms.config["t_max"] == 20000)
    print(json.dumps(summary["metrics"]))


if __name__ == "__main__":
    main()
