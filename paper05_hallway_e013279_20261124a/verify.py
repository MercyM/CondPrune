"""Replay saved traces with SMSMAC and the original unmodified HallwayEnv."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


class StepBatch(dict):
    batch_size = 1
    device = "cpu"


@torch.no_grad()
def verify(checkout, sms_dir, full_dir, results):
    sys.path.insert(0, str(checkout.resolve() / "src"))
    from controllers.sms_controller import SMSMAC
    from envs.hallway import HallwayEnv
    torch.set_num_threads(1)
    arms = json.loads((results / "episodes.json").read_text())
    checked = {}
    for name, episodes in arms.items():
        path = full_dir if name == "fullcomm" else sms_dir
        cfg = json.loads((path / "config.json").read_text())
        args = SimpleNamespace(**cfg, n_agents=4, n_actions=3)
        mac = SMSMAC({"obs": {"vshape": 2}}, {"agents": 4}, args)
        mac.load_models(path / "final")
        env = HallwayEnv(**cfg["env_args"])
        steps = int((path / "final/steps.txt").read_text())
        replayed = 0
        for ep in episodes:
            env.reset()
            env.state_n[:] = ep["start"]
            mac.init_hidden(1)
            byte_count = 0
            ret = 0
            for index, s in enumerate(ep["trajectory"]):
                assert env.state_n.tolist() == s["state"]
                obs = torch.tensor(np.asarray(env.get_obs()), dtype=torch.float32)[None,None]
                avail = torch.tensor(env.get_avail_actions())[None,None]
                b = StepBatch(obs=obs, avail_actions=avail)
                if name.endswith("_budget"):
                    actual_mask = torch.zeros(1,4,4)
                    for i,j in enumerate(s["second"]):
                        assert j not in (i,(i+1)%4)
                        actual_mask[0,i,[(i+1)%4,j]] = 1
                    p = mac.forward(b, 0, steps, test_mode=True, msg_mask_agent=actual_mask)
                    acts = mac.action_selector.select_action(p, avail[:,0], steps, test_mode=True)
                else:
                    acts = mac.select_actions(b, 0, steps, test_mode=True)
                    actual_mask = mac.msg_count
                assert acts[0].tolist() == s["actions"]
                assert [v.nonzero().flatten().tolist() for v in actual_mask[0]] == s["edges"]
                byte_count += int(actual_mask.sum()) * 8 * 4
                reward, done, _ = env.step(acts[0].tolist())
                assert reward == s["reward"] and done == (index == ep["steps"]-1)
                ret += reward
                replayed += 1
            assert ret == ep["reward"] and byte_count == ep["payload_bytes"]
        checked[name] = replayed
    (results / "replay_check.json").write_text(json.dumps(checked, indent=2))
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("checkout", "sms", "fullcomm", "results"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(verify(a.checkout, a.sms, a.fullcomm, a.results))
