"""Evaluate the archived final PP policies on a new set of paired starts."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from evaluate import episode, fingerprint
from evaluate_pp_budget import run_episode
from evaluate_pp_external import load_models, run_world
from evaluate_prune_pp import load
from frozen_signal_audit import summarize
from predator_prey import PredatorPrey
from train import read, write


SEEDS = (17, 29, 43)
ROUTED = ("random2", "sms2", "condprune")


def lock_worlds():
    env = PredatorPrey(17)
    excluded = set()
    for seed in (*range(82_517_000, 82_517_128), *range(82_518_000, 82_518_032)):
        env.reset(seed=seed)
        excluded.add(fingerprint(env))
    worlds = []
    for seed in range(83_512_000, 83_513_000):
        env.reset(seed=seed)
        initial = fingerprint(env)
        if initial in excluded:
            continue
        excluded.add(initial)
        worlds.append(dict(index=len(worlds), seed=seed, initial=initial))
        if len(worlds) == 128:
            return worlds
    raise RuntimeError("Unable to construct 128 independent starts")


def initialize(root, seed, t2_source):
    torch.set_num_threads(1)
    late = root / "condprune_closeout" / f"pp-{seed}"
    original = root.parent
    zero = original if seed == 17 else root / "final_multiseed" / f"seed{seed}" / "pp"
    paths = {
        "zero": zero,
        "full500": original if seed == 17 else late,
        "full800": root if seed == 17 else late,
        "random2": original / "pp_warm_seed17" if seed == 17 else late,
        "sms2": original / "pp_warm_seed17" if seed == 17 else late,
        "condprune": late,
    }
    global policies
    policies = {}
    for arm, path in paths.items():
        folder = path / ({"zero": "pp-zero", "full500": "pp-full"}.get(arm, arm)
                         if seed == 17 else arm)
        policies[arm] = load(folder.parent, seed, arm, folder=folder)
    calibration = read(late / "paired" / "result.json")["calibration"]
    threshold = calibration["measurements"][-1]["threshold"]
    policies["condprune"][0].gate_threshold = float("inf") if threshold == "all_closed" else threshold
    load_models(root if seed == 17 else late, t2_source)


def play(world):
    rows = run_world(world["index"], world["seed"])
    for arm, (model, cfg, _) in policies.items():
        if arm in ROUTED:
            rows[arm] = run_episode(world, model)
        else:
            rows[arm] = episode(PredatorPrey(**cfg["env_args"]), "pp", world, model)
    if any(row["initial"] != world["initial"] for row in rows.values()):
        raise ValueError(f"Unpaired initial state at world {world['index']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--t2-source", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    worlds = lock_worlds()
    write(args.output / "independent_worlds.json", worlds)
    notes = []
    for seed in SEEDS:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(args.reference, seed, args.t2_source)) as pool:
            rows = list(pool.map(play, worlds, chunksize=2))
        write(args.output / f"seed{seed}.json", rows)
        metrics = summarize(tuple(rows[0]), rows)
        notes.extend(dict(seed=seed, method=arm, **values) for arm, values in metrics.items())
        print(f"Seed {seed}: {len(rows)} independent worlds checked", flush=True)
    with (args.output / "independent_per_seed.csv").open("w", newline="") as file:
        output = csv.DictWriter(file, fieldnames=tuple(notes[0]))
        output.writeheader()
        output.writerows(notes)


if __name__ == "__main__":
    main()
