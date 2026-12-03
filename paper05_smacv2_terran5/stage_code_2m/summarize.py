"""Summarize completed paired trajectories, counting each training seed once."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, stdev


SEEDS = (17, 29, 43, 59, 71)


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(path)


def summarize(results, seed):
    work = results / f"compare{seed}"
    totals = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(Counter))
    pairs = []
    changes = work/"changed_partners.jsonl.gz"
    tmp = changes.with_suffix(".partial")
    with gzip.open(work/"paired.jsonl.gz", "rt") as source, gzip.open(tmp, "wt") as events:
        for index in range(256):
            rows = [json.loads(next(source)) for _ in range(2)]
            assert [r["arm"] for r in rows] == ["sms","p05"]
            assert all(r["index"] == index for r in rows)
            assert rows[0]["initial_hash"] == rows[1]["initial_hash"]
            for r in rows:
                arm = r["arm"]
                t = totals[arm]
                t["wins"] += int(r["won"])
                t["team_return"] += r["team_return"]
                t["steps"] += len(r["trace"])
                for step in r["trace"]:
                    sms, p05, first = (dict(step[k]) for k in ("sms_second","p05_second","first"))
                    assert sms.keys() == p05.keys()
                    assert step["payload_bytes"] == 32*(len(first)+len(sms))
                    t["bytes"] += step["payload_bytes"]
                    t["alive_receiver_steps"] += sum(not mask[0] for mask in step["available"])
                    for i in step["receivers_with_choice"]:
                        can_target = any(step["available"][i][6:])
                        group = ("heal" if step["role"][i][2] else "attack") if can_target else "neither"
                        changed = sms[i] != p05[i]
                        action_changed = step["sms_actions"][i] != step["p05_actions"][i]
                        assert changed or not action_changed
                        for counter in (t, groups[arm][group]):
                            counter["eligible"] += 1
                            counter["changed_partners"] += int(changed)
                            counter["changed_actions"] += int(action_changed)
                        if changed:
                            event = dict(scenario=index, trajectory=arm, step=step["step"],
                                         state_hash=step["state_hash"], receiver=i, first=first[i],
                                         sms_second=sms[i], p05_second=p05[i], opportunity=group,
                                         sms_action=step["sms_actions"][i], p05_action=step["p05_actions"][i])
                            events.write(json.dumps(event)+"\n")
            pairs.append(dict(scenario=index, sms_win=rows[0]["won"], p05_win=rows[1]["won"],
                              return_delta=rows[1]["team_return"]-rows[0]["team_return"]))
        assert next(source, None) is None
    tmp.replace(changes)
    for t in totals.values():
        t["win_rate"] = t["wins"]/256
        t["mean_return"] = t["team_return"]/256
        t["bytes_per_team_step"] = t["bytes"]/t["steps"]
        t["bytes_per_alive_receiver_step"] = t["bytes"]/t["alive_receiver_steps"]
        t["bytes_per_episode"] = t["bytes"]/256
    reference = json.loads((work/"scores.json").read_text())
    assert reference["n"] == len(pairs)
    assert all(reference["wins"][k] == v["wins"] for k,v in totals.items())
    write(work/"seed_summary.json", dict(seed=seed, n=256, totals=totals, by_opportunity=groups,
          win_difference_pp=100*(totals["p05"]["win_rate"]-totals["sms"]["win_rate"]),
          p05_only=sum(p["p05_win"] and not p["sms_win"] for p in pairs),
          sms_only=sum(p["sms_win"] and not p["p05_win"] for p in pairs),
          both_win=sum(p["p05_win"] and p["sms_win"] for p in pairs),
          both_lose=sum(not p["p05_win"] and not p["sms_win"] for p in pairs), pairs=pairs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a = p.parse_args()
    summarize(a.results,a.seed)
    from report import seed_report, aggregate_report
    seed_report(a.results/f"compare{a.seed}")
    # Only publish the registered five-seed comparison when every seed has finished.
    paths = [a.results/f"compare{s}"/"seed_summary.json" for s in SEEDS]
    if all(path.is_file() for path in paths):
        import fcntl
        with (a.results/"aggregate.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            data = [json.loads(path.read_text()) for path in paths]
            diffs = [s["win_difference_pp"] for s in data]
            center = mean(diffs)
            half = 2.7764451051977987*stdev(diffs)/(5**0.5)
            write(a.results/"main_comparison.json",dict(seeds=SEEDS, scenarios_per_seed=256,
                  paired_win_difference_pp=diffs, mean_pp=center, ci95_pp=[center-half,center+half],
                  arms={arm:{metric:mean(s["totals"][arm][metric] for s in data)
                       for metric in ("win_rate","mean_return","bytes_per_episode","bytes_per_team_step",
                                      "bytes_per_alive_receiver_step")} for arm in ("sms","p05")}))
            aggregate_report(a.results)


if __name__ == "__main__":
    main()
