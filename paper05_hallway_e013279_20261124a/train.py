"""Train from a pinned SMS checkout using its on/off-policy runner and YAML."""
import argparse
import json
import random
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkout", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("method", choices=["sms", "fullcomm"])
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    src = a.checkout.resolve() / "src"
    sys.path.insert(0, str(src))
    from utils.logging import Logger, get_logger
    from runners.parallel_runner import ParallelRunner
    from envs import REGISTRY
    from envs.hallway import HallwayEnv
    from multiprocessing import current_process

    def seeded_hallway(**kwargs):
        # HallwayEnv draws an internal seed from Python's random in each worker.
        random.seed(a.seed * 1000 + current_process()._identity[-1])
        return HallwayEnv(**kwargs)

    REGISTRY["hallway"] = seeded_hallway
    cfg = {}
    for name in ("default", "envs/hallway", "algs/" + a.method):
        cfg.update(yaml.safe_load((src / "config" / (name + ".yaml")).read_text()))
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg.update(seed=a.seed, device="cpu", use_cuda=False, use_tensorboard=False,
               unique_token=a.method, local_results_path=str(out), name=a.method + "_hw")
    cfg["env_args"]["seed"] = a.seed
    if a.pilot:
        cfg.update(t_max=20000, test_interval=5000, test_nepisode=32,
                   save_model_interval=5000, learner_log_interval=5000,
                   runner_log_interval=5000, log_interval=5000)
        if a.method == "sms":
            cfg["start_msg_select_timestep"] = 3000
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    # Save the last actor, including its deployed selector, after the last update.
    # The original runner otherwise only saves at periodic intervals.
    close = ParallelRunner.close_env
    def close_and_save(runner):
        close(runner)
        final = out / "final"
        final.mkdir()
        runner.mac.save_models(final)
        (final / "steps.txt").write_text(str(runner.t_env))
    ParallelRunner.close_env = close_and_save
    module = runpy.run_path(str(src / "run" / "on_off_run.py"))
    module["run_sequential"](SimpleNamespace(**cfg), Logger(get_logger()))


if __name__ == "__main__":
    main()
