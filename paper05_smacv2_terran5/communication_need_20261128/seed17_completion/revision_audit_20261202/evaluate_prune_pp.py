"""Screen curriculum backbones and evaluate the matched no-signal PP arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import torch

from baselines import RecurrentQ
from evaluate import episode
from evaluate_pp_budget import calibrate_signaling, run_episode
from evaluate_pp_external import load_models, run_world
from frozen_signal_audit import summarize
from pp_routing import PRUNE_ARM, PRUNE_BUDGET, RoutedQ
from predator_prey import PredatorPrey
from train import read, write


def load(root, seed, arm, folder=None):
    folder = root/arm if folder is None else folder
    cfg = read(folder/"config.json")
    check = read(folder/"done.json")
    file = folder/"checkpoint.th"
    assert check["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert cfg["seed"] == seed
    data = torch.load(file, map_location="cpu")
    assert data["steps"] == check["steps"]
    if arm == "zero" or arm.startswith("full"):
        model = RecurrentQ(cfg["info"], arm != "zero", False)
    else:
        model = RoutedQ(cfg["info"], arm, "global")
    model.load_state_dict(data["agent"])
    return model.eval(), cfg, check


def setup(root, models, external):
    global policies, include_external
    torch.set_num_threads(1)
    policies, include_external = models, external
    if external:
        load_models(root)


def play(index):
    world = dict(index=index, seed=82_517_000+index)
    row = run_world(index) if include_external else {}
    for arm, (model, cfg, _) in policies.items():
        if arm.startswith("full"):
            row[arm] = episode(PredatorPrey(**cfg["env_args"]), "pp", world, model)
        else:
            row[arm] = run_episode(world, model)
    assert len({rec["initial"] for rec in row.values()}) == 1
    return row


def evaluate(root, seed, reference, screen):
    torch.set_num_threads(1)
    external = not screen and seed != 17
    arms = ("full500",) if screen else ((PRUNE_ARM, "full800", "random2", "sms2") if external else (PRUNE_ARM,))
    models = {arm: load(root, seed, arm) for arm in arms}
    source = read(root/"full500/done.json")
    assert 500_000 <= source["steps"] < 500_400
    if seed != 17:
        base_config = read(root/"full500/config.json")
        assert base_config["capture_curriculum"]["no_miss_penalty_steps"] == 100_000
        assert read(root/"full500/curriculum_transition.json")["capture_only_transitions"] == 100_000
        assert base_config["env_args"]["miss_penalty"] == .5
    calibration = calibrate_signaling(models[PRUNE_ARM][0], target=PRUNE_BUDGET-8) if PRUNE_ARM in models else None
    if not screen:
        for arm in (*arms, *(("tarmac", "t2mac") if external else ())):
            cfg = read(root/arm/"config.json")
            assert cfg["seed"] == seed and cfg["warm_source"]["sha256"] == source["sha256"]
            assert cfg["budget"] == read(root/arm/"done.json")["steps"] == 300_000
    with ProcessPoolExecutor(max_workers=8, initializer=setup, initargs=(root, models, external)) as pool:
        rows = list(pool.map(play, range(128)))
    out = root/("screen" if screen else "paired")
    out.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        previous = read(reference/f"{i:03}.json")
        assert next(iter(row.values()))["initial"] == previous["original"]["initial"]
        write(out/f"{i:03}.json", row)
    result = dict(seed=seed, arms=summarize(tuple(rows[0]), rows), calibration=calibration, source=source)
    if screen:
        result["passed"] = result["arms"]["full500"]["captured"] >= 100
    write(out/"result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("reference", type=Path)
    p.add_argument("--screen", action="store_true")
    a = p.parse_args()
    evaluate(a.root, a.seed, a.reference, a.screen)
