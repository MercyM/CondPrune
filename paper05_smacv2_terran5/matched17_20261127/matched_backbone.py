"""Continue the shared stage actor in an isolated SMS checkout with aligned labels."""
import argparse
import hashlib
import json
import random
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    for key in ("sms", "previous", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    src = args.sms.resolve() / "src"
    old = args.previous.resolve()
    out = args.out.resolve()
    from absl import flags
    sys.path.insert(0, str(src))
    from envs import REGISTRY as envs
    from learners import REGISTRY as learners
    from learners.sms_learner import SMSLearner
    from modules.agents import REGISTRY as agents
    from runners.parallel_runner import ParallelRunner
    from terran import BudgetSMSAgent, make_env
    from utils.logging import Logger, get_logger

    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["paper05"])
    config = json.loads((old / "config.json").read_text())
    warm = 2_004_643
    parent = old / "models" / "sms_seed17"
    digest = hashlib.sha256((parent / str(warm) / "agent.th").read_bytes()).hexdigest()
    snapshot = old.parent / "stage_seed17_2m/checkpoint/checkpoint.json"
    assert digest == json.loads(snapshot.read_text())["agent_sha256"]
    config.update(t_max=warm + 16384, checkpoint_path=str(parent), load_step=warm,
                  local_results_path=str(out), save_model=False)
    config["env_args"]["seed"] = 117
    assert 'th.stack(smvs, dim=1)' in (src / "learners/sms_learner.py").read_text()
    out.mkdir(parents=True, exist_ok=False)
    envs["terran5"] = make_env
    agents["terran_sms"] = BudgetSMSAgent
    random.seed(117)
    np.random.seed(117)
    torch.manual_seed(117)
    torch.set_num_threads(1)
    live = {}

    class ExportLearner(SMSLearner):
        def load_models(self, path):
            super().load_models(path)
            self.selector.load_state_dict(torch.load(Path(path)/"selector.th", map_location="cpu"))
            live["learner"] = self

    class ExportRunner(ParallelRunner):
        def close_env(self):
            super().close_env()
            live["steps"] = self.t_env

    from runners import REGISTRY as runners
    learners[config["learner"]] = ExportLearner
    runners[config["runner"]] = ExportRunner
    (out / "config.json").write_text(json.dumps(config, indent=2))
    runpy.run_path(str(src/"run/on_off_run.py"))["run_sequential"](
        SimpleNamespace(**config), Logger(get_logger()))
    learner = live["learner"]
    final = out / "final"
    final.mkdir()
    learner.mac.save_models(final)
    torch.save(dict(critic1=learner.critic1.state_dict(), critic2=learner.critic2.state_dict(),
                    mixer=learner.mixer.state_dict(), target=learner.target_mac.agent.state_dict(),
                    state_shape=learner.args.state_shape), final/"teacher.th")
    (final/"summary.json").write_text(json.dumps(dict(steps=live["steps"], warm_steps=warm,
        parent_sha256=digest, corrected_steps=live["steps"]-warm,
        agent_sha256=hashlib.sha256((final/"agent.th").read_bytes()).hexdigest(),
        critic_initialization="fresh; upstream checkpoint omits critics and critic optimizer"),indent=2))


if __name__ == "__main__":
    main()

