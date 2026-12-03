"""Apply seed17's PP evaluation to a completed seed-specific training suite."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import torch

from baselines import RecurrentQ
from evaluate import episode
from evaluate_homogeneous_signal import calibrate_signaling
from evaluate_pp_budget import run_episode
from evaluate_pp_external import MODELS, load_models, run_world
from frozen_signal_audit import SignalControl, summarize
from pp_routing import RoutedQ
from predator_prey import PredatorPrey
from train import read, write


ARM_PATHS = dict(zero="zero", full500="full500", full800="full800", random2="random2",
                 sms2="sms2", signaling_gate="signaling_gate")


def checkpoint(root, label, seed):
    path = root / ARM_PATHS[label]
    cfg, done = read(path/"config.json"), read(path/"done.json")
    file = path/"checkpoint.th"
    assert cfg["seed"] == seed and hashlib.sha256(file.read_bytes()).hexdigest() == done["sha256"]
    snapshot = torch.load(file, map_location="cpu")
    assert snapshot["steps"] == done["steps"]
    if label in ("zero", "full500"):
        assert cfg["budget"] == 500_000 and 500_000 <= done["steps"] < 500_400
    else:
        assert cfg["budget"] == done["steps"] == 300_000 and cfg["scope"] == "global"
    return cfg, done, snapshot


def setup(root, seed, shared):
    global policies
    torch.set_num_threads(1)
    load_models(root)
    policies = shared


def paired(index):
    world = dict(index=index, seed=82_517_000+index)
    row = run_world(index)
    for arm, (agent, cfg) in policies.items():
        if arm in ("zero", "full500", "full800"):
            row[arm] = episode(PredatorPrey(**cfg["env_args"]), "pp", world, agent)
        elif arm == "signaling_gate":
            agent.mode = "original"
            row[arm] = run_episode(world, agent)
            agent.mode = "zero"
            row["signal_zero"] = run_episode(world, agent)
        else:
            row[arm] = run_episode(world, agent)
    assert len({r["initial"] for r in row.values()}) == 1
    return row


def evaluate(root, seed, original):
    torch.set_num_threads(1)
    shared, records = {}, {}
    for label in ARM_PATHS:
        cfg, record, stored = checkpoint(root, label, seed)
        records[label] = record
        if label not in ("zero", "full500"):
            assert cfg["warm_source"]["sha256"] == records["full500"]["sha256"]
        if label in ("zero", "full500", "full800"):
            agent = RecurrentQ(cfg["info"], label != "zero", False)
        elif label == "signaling_gate":
            agent = SignalControl(cfg["info"], label, "global")
            agent.mode = "original"
        else:
            agent = RoutedQ(cfg["info"], label, "global")
        agent.load_state_dict(stored["agent"])
        shared[label] = (agent.eval(), cfg)
    gate = shared["signaling_gate"][0]
    calibration = calibrate_signaling(gate)
    for arm in ("tarmac", "t2mac"):
        cfg = read(root/arm/"config.json")
        assert cfg["seed"] == seed and cfg["warm_source"]["sha256"] == records["full500"]["sha256"]
        records[arm] = read(root/arm/"done.json")
    with ProcessPoolExecutor(max_workers=8, initializer=setup, initargs=(root, seed, shared)) as jobs:
        rows = list(jobs.map(paired, range(128)))
    out = root/"paired"
    out.mkdir(exist_ok=True)
    for index, row in enumerate(rows):
        reference = read(original/f"{index:03}.json")
        assert row["signaling_gate"]["initial"] == reference["original"]["initial"]
        write(out/f"{index:03}.json", row)
    values = summarize(tuple(rows[0]), rows)
    for arm in ("signaling_gate", "signal_zero", "random2", "sms2", "tarmac", "t2mac"):
        values[arm]["within_budget"] = values[arm]["bytes_per_team_step"] <= 384
    write(out/"result.json", dict(seed=seed, arms=values, calibration=calibration, records=records,
                                 t2mac_audit=read(root/"t2mac/router_audit.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.seed, args.original)
