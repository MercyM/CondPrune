"""Reuse the original 128 Predator–Prey worlds and summarize all five arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import torch

from baselines import greedy
from evaluate import locked_reset
from pp_routing import ARMS, RoutedQ, prey_visible
from predator_prey import PredatorPrey
from train import read, write


@torch.no_grad()
def run_episode(world, model):
    env = PredatorPrey(17)
    initial = locked_reset(env, "pp", world)
    generator = torch.Generator().manual_seed(91_000_000 + world["index"])
    last = torch.zeros(1, 1, model.n, model.actions)
    memory, score, sent, peak = None, 0., 0, 0
    # Rows: whether the receiving predator can see prey. Columns: all
    # decisions, eligible decisions, total extra, possible extra, real choice.
    usage = torch.zeros(2, 5, dtype=torch.long)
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
            if model.arm != "condgate":
                assert (route.sum(-1) == 2).all()
        elif model.arm != "condgate":
            assert int(route.sum(-1).max()) <= 2
        delivered = int(route.sum())
        sent += delivered
        peak = max(peak, delivered)
        sees = prey_visible(obs)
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
            return dict(initial=initial, won=bool(info["battle_won"]), captured=info["captured"],
                        score=score, steps=step+1, bytes=sent*32, max_bytes_step=peak*32, usage=usage.tolist())
        last.zero_().scatter_(-1, actions.unsqueeze(-1), 1)
    raise RuntimeError("Predator–Prey exceeded its episode limit")


def paired_game(world, models, old_dir, out):
    index = world["index"]
    original = read(old_dir / f"{index:03}.json")
    row = {**original, **{arm: run_episode(world, model) for arm, model in models.items()}}
    assert row["index"] == index
    assert len({row[arm]["initial"] for arm in ("zero", "full", *ARMS)}) == 1
    write(out / f"{index:03}.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--screen-decision", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    old = read(args.original / "inputs.json")
    worlds = old["worlds"]
    assert worlds == [dict(index=i, seed=82_517_000+i) for i in range(128)]
    screening = args.screen_decision is not None
    out = args.root / ("screening" if screening else "paired")
    out.mkdir(exist_ok=True)
    models, trains = {}, dict(old["trains"])
    for arm in ARMS:
        path = args.root / arm
        cfg = read(path / "config.json")
        done = read(path / ("screen.json" if screening else "done.json"))
        steps = 250_000 if screening else 500_000
        assert cfg["arm"] == arm and cfg["seed"] == 17 and done["steps"] == steps
        data = path / "checkpoint.th"
        assert hashlib.sha256(data.read_bytes()).hexdigest() == done["sha256"]
        weights = torch.load(data, map_location="cpu")
        assert weights["steps"] == done["steps"]
        model = RoutedQ(cfg["info"], arm, cfg.get("scope", "visible"))
        model.load_state_dict(weights["agent"])
        models[arm] = model.eval()
        trains[arm] = done
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(paired_game, w, models, args.original, out) for w in worlds]
        rows = [job.result() for job in jobs]
    metrics, usage = {}, {}
    for arm in ("zero", "full", *ARMS):
        data = [row[arm] for row in rows]
        metrics[arm] = dict(captured=sum(r["captured"] for r in data),
                            won=sum(r["won"] for r in data), games=len(data),
                            mean_return=sum(r["score"] for r in data)/len(data),
                            bytes_per_team_step=sum(r["bytes"] for r in data)/sum(r["steps"] for r in data),
                            train=trains[arm])
        if arm in ARMS:
            counts = torch.tensor([r["usage"] for r in data]).sum(0).tolist()
            usage[arm] = dict(zip(("no_prey_seen", "prey_seen"), [
                dict(decisions=all_steps, eligible=eligible, extra=extra, possible_extra=possible,
                     with_two_or_more_candidates=real_choice, extra_per_decision=extra/all_steps,
                     extra_per_eligible=extra/eligible if eligible else None,
                     share_of_possible_extra=extra/possible if possible else None)
                for all_steps, eligible, extra, possible, real_choice in counts]))
            metrics[arm]["peak_bytes_per_team_step"] = max(r["max_bytes_step"] for r in data)
            metrics[arm]["within_384_byte_average"] = metrics[arm]["bytes_per_team_step"] <= 384.
    write(out / "result.json", dict(arms=metrics, gate_usage=usage, worlds=worlds))
    if screening:
        catches = metrics["random2"]["captured"]
        write(args.screen_decision, {"continue": catches > 0, "random2_captures": catches,
                                     "games": len(worlds), "training_steps": steps})


if __name__ == "__main__":
    main()
