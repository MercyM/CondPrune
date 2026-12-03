"""Reuse the original 128 Predator–Prey worlds and summarize all five arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from math import isfinite
from pathlib import Path

import torch

from baselines import greedy
from evaluate import locked_reset
from pp_routing import ARMS, GATED_ARMS, HETERO_ARMS, SIGNAL_BYTES, WARM_ARMS, RoutedQ, capture_ready, prey_visible
from predator_prey import HeterogeneousPredatorPrey, PredatorPrey
from train import read, write


@torch.no_grad()
def run_episode(world, model):
    factory = HeterogeneousPredatorPrey if model.heterogeneous else PredatorPrey
    env = factory(17, grid_size=model.side, miss_penalty=model.miss_penalty,
                  prey_count=model.prey_count, episode_limit=model.episode_limit)
    initial = locked_reset(env, "pp", world)
    generator = torch.Generator().manual_seed(91_000_000 + world["index"])
    last = torch.zeros(1, 1, model.n, model.actions)
    memory, score, sent, peak = None, 0., 0, 0
    # Rows: whether the receiving predator can see prey. Columns: all
    # decisions, eligible decisions, total extra, possible extra, real choice.
    usage = torch.zeros(2, 5, dtype=torch.long)
    # Decision count, extra scout/hunter, possible extra scout/hunter,
    # fixed scout/hunter. All counts are for hunter receivers.
    role_usage = torch.zeros(3, 7, dtype=torch.long)
    signal_stats = torch.zeros(2, 2, 2, dtype=torch.float64)
    for step in range(env.episode_limit):
        obs = torch.from_numpy(env.get_obs())[None, None]
        legal = torch.from_numpy(env.get_avail_actions())[None, None]
        noise = None
        if model.arm == "random2":
            noise = torch.rand(1, 1, model.n, model.peer_count, generator=generator)
        h, memory, packets, reachable, first, remaining, _, extra, _ = model.routed(
            obs, last, legal, noise, memory)
        route = first | extra
        assert not (route & ~reachable).any()
        if model.scope == "global":
            assert (first.sum(-1) == 1).all() and (remaining.sum(-1) == 4).all()
            if model.arm not in GATED_ARMS:
                expected = 1 if model.arm == "fixed1" else 2
                assert (route.sum(-1) == expected).all()
        elif model.arm not in GATED_ARMS:
            assert int(route.sum(-1).max()) <= 2
        delivered = int(route.sum())
        sent += delivered
        peak = max(peak, delivered)
        sees = prey_visible(obs)
        if model.arm == "signaling_gate":
            ready = capture_ready(obs, legal)
            hunter = legal[..., 5]
            scout_edges = (model.peers < 2).expand_as(extra)
            roles = (hunter & ~sees, hunter & sees, hunter & ready)
            for i, group in enumerate(roles):
                role_usage[i, 0] += group.sum()
                for offset, routes in enumerate((extra, remaining, first)):
                    role_usage[i, 1 + offset * 2] += (routes[group] & scout_edges[group]).sum()
                    role_usage[i, 2 + offset * 2] += (routes[group] & ~scout_edges[group]).sum()
            signals = model.signal(h)
            for i, role in enumerate((~hunter, hunter)):
                for j, visible in enumerate((~sees, sees)):
                    measured = signals[role & visible]
                    signal_stats[i, j, 0] += measured.numel()
                    signal_stats[i, j, 1] += measured.double().sum()
        for i in range(2):
            mask = sees == bool(i)
            available = remaining.sum(-1)[mask]
            usage[i, 0] += mask.sum()
            usage[i, 1] += (available > 0).sum()
            usage[i, 2] += extra.sum(-1)[mask].sum()
            usage[i, 3] += available.sum()
            usage[i, 4] += (available >= 2).sum()
        actions = greedy(model.q(h, packets, route), legal)
        reward, done, info = env.step(actions[0, 0].tolist())
        score += float(reward)
        if done:
            signal_bytes = SIGNAL_BYTES if model.arm == "signaling_gate" else 0
            result = dict(initial=initial, won=bool(info["battle_won"]), captured=info["captured"],
                          score=score, steps=step+1, bytes=sent*32+signal_bytes*(step+1),
                          max_bytes_step=peak*32+signal_bytes, usage=usage.tolist())
            if model.arm == "signaling_gate":
                result.update(role_usage=role_usage.tolist(), signal_stats=signal_stats.tolist())
            return result
        last.zero_().scatter_(-1, actions.unsqueeze(-1), 1)
    raise RuntimeError("Predator–Prey exceeded its episode limit")


def paired_game(world, models, references, old_dir, out):
    index = world["index"]
    original = read(old_dir / f"{index:03}.json")
    row = {"index": index, **{arm: original[arm] for arm in references},
           **{arm: run_episode(world, model) for arm, model in models.items()}}
    assert original["index"] == index
    assert len({row[arm]["initial"] for arm in (*references, *models)}) == 1
    write(out / f"{index:03}.json", row)
    return row


def initialize_worker(models, references, original, out):
    global runner_inputs
    runner_inputs = (models, references, original, out)


def evaluate_world(world):
    return paired_game(world, *runner_inputs)


def calibrate_signaling(model, target=376.):
    # Set the inference cutoff on independent development seeds. A small
    # margin limits overshooting the average budget on the locked starts.
    worlds = [dict(index=i, seed=82_518_000+i) for i in range(32)]
    measurements = []
    for threshold in (0., .125, .25, .5, 1., 2., 4., 8., 16., float("inf")):
        model.gate_threshold = threshold
        episodes = [run_episode(world, model) for world in worlds]
        rate = sum(e["bytes"] for e in episodes) / sum(e["steps"] for e in episodes)
        measurements.append(dict(threshold=threshold if isfinite(threshold) else "all_closed",
                                 bytes_per_team_step=rate))
        if rate <= target:
            return dict(dev_worlds=worlds, measurements=measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--screen-decision", type=Path)
    parser.add_argument("--warm-fullcomm", action="store_true")
    parser.add_argument("--heterogeneous", action="store_true")
    parser.add_argument("--gate-threshold", type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    old = read(args.original / "inputs.json")
    worlds = old["worlds"]
    assert worlds == [dict(index=i, seed=82_517_000+i) for i in range(128)]
    screening = args.screen_decision is not None
    if screening and args.warm_fullcomm:
        parser.error("Warm-start evaluation has no early-stop screen")
    arms = HETERO_ARMS if args.heterogeneous else (WARM_ARMS if args.warm_fullcomm else ARMS)
    references = ("full",) if args.warm_fullcomm and not args.heterogeneous else ("zero", "full")
    out = args.root / ("screening" if screening else "paired")
    out.mkdir(exist_ok=True)
    models, trains = {}, dict(old["trains"])
    calibration = None
    for arm in arms:
        path = args.root / arm
        cfg = read(path / "config.json")
        done = read(path / ("screen.json" if screening else "done.json"))
        steps = 300_000 if args.warm_fullcomm else (250_000 if screening else 500_000)
        assert cfg["arm"] == arm and cfg["seed"] == 17 and done["steps"] == steps
        if args.warm_fullcomm:
            assert cfg["scope"] == "global" and cfg["warm_source"]["sha256"] == old["trains"]["full"]["sha256"]
        data = path / "checkpoint.th"
        assert hashlib.sha256(data.read_bytes()).hexdigest() == done["sha256"]
        weights = torch.load(data, map_location="cpu")
        assert weights["steps"] == done["steps"]
        model = RoutedQ(cfg["info"], arm, cfg.get("scope", "visible"))
        model.load_state_dict(weights["agent"])
        if arm == "signaling_gate":
            if args.gate_threshold is None:
                calibration = calibrate_signaling(model)
            else:
                model.gate_threshold = args.gate_threshold
        models[arm] = model.eval()
        trains[arm] = done
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(models, references, args.original, out)) as pool:
        rows = list(pool.map(evaluate_world, worlds))
    metrics, usage = {}, {}
    for arm in (*references, *arms):
        data = [row[arm] for row in rows]
        metrics[arm] = dict(captured=sum(r["captured"] for r in data),
                            won=sum(r["won"] for r in data), games=len(data),
                            mean_return=sum(r["score"] for r in data)/len(data),
                            bytes_per_team_step=sum(r["bytes"] for r in data)/sum(r["steps"] for r in data),
                            train=trains[arm])
        if arm in arms:
            counts = torch.tensor([r["usage"] for r in data]).sum(0).tolist()
            usage[arm] = dict(zip(("no_prey_seen", "prey_seen"), [
                dict(decisions=all_steps, eligible=eligible, extra=extra, possible_extra=possible,
                     with_two_or_more_candidates=real_choice, extra_per_decision=extra/all_steps,
                     extra_per_eligible=extra/eligible if eligible else None,
                     share_of_possible_extra=extra/possible if possible else None)
                for all_steps, eligible, extra, possible, real_choice in counts]))
            metrics[arm]["peak_bytes_per_team_step"] = max(r["max_bytes_step"] for r in data)
            metrics[arm]["within_384_byte_average"] = metrics[arm]["bytes_per_team_step"] <= 384.
    results = dict(arms=metrics, gate_usage=usage, worlds=worlds)
    if args.heterogeneous:
        counts = torch.tensor([row["signaling_gate"]["role_usage"] for row in rows]).sum(0).tolist()
        results["hunter_requests"] = {}
        for key, values in zip(("unseen", "seen", "ready"), counts):
            decisions, scout, hunter, can_scout, can_hunter, anchor_scout, anchor_hunter = values
            results["hunter_requests"][key] = dict(
                decisions=decisions, scout_total=scout, hunter_total=hunter,
                scout_per_decision=scout/decisions if decisions else None,
                hunter_per_decision=hunter/decisions if decisions else None,
                scout_selection_rate=scout/can_scout if can_scout else None,
                hunter_selection_rate=hunter/can_hunter if can_hunter else None,
                anchor_scout=anchor_scout, anchor_hunter=anchor_hunter,
            )
        counts = torch.tensor([row["signaling_gate"]["signal_stats"] for row in rows], dtype=torch.float64).sum(0).tolist()
        results["signal_means"] = {role: {condition: dict(count=int(n), mean=s/n if n else None)
                                            for condition, (n, s) in zip(("unseen", "seen"), values)}
                                    for role, values in zip(("scout", "hunter"), counts)}
        threshold = models["signaling_gate"].gate_threshold
        results["gate_threshold"] = threshold if isfinite(threshold) else "all_closed"
        results["budget_calibration"] = calibration
    write(out / "result.json", results)
    if screening:
        catches = metrics["random2"]["captured"]
        write(args.screen_decision, {"continue": catches > 0, "random2_captures": catches,
                                     "games": len(worlds), "training_steps": steps})


if __name__ == "__main__":
    main()
