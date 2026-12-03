"""Summarize the three seeds and export the paper's quantitative figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_native_listener_seed17 import LABELS, STYLES, pareto, read, rows_from_log, settings
from plot_listener_diagnostics import save


SEEDS = (17, 29, 43)
PP = ("zero", "full500", "full800", "random2", "sms2", "tarmac", "t2mac", "signaling_gate")
LS = ("zero", "full", "random2", "sms2", "signaling_gate")
NAME = dict(LABELS, signal_zero="Signal zero", signal_shuffle="Signal shuffle")
WORLDS = 128
T_95_DF2 = 4.302652729911275
LISTENER_SIGNAL_BYTES = 32


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def csv_file(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def pp_rounds(output, ref, seed):
    if seed != 17:
        folder = output/f"seed{seed}"/"pp/paired"
        return [read(folder/f"{i:03}.json") for i in range(WORLDS)]
    rows = []
    for i in range(WORLDS):
        name = f"{i:03}.json"
        old = read(ref/"../pp_homo_signal_seed17/paired"/name)
        audit = read(ref/"signal_audit"/name)
        external = read(ref/"external"/name)
        rows.append(dict(zero=old["zero"], full500=old["full"], full800=read(ref/"upper"/name),
                         random2=old["random2"], sms2=old["sms2"], **external,
                         signaling_gate=audit["original"], signal_zero=audit["zero"]))
    return rows


def ls_rounds(output, ref, seed):
    if seed == 17:
        anchors, sparse, audit = ref/"../ls_native_dop_seed17/paired", ref/"listener/paired", ref/"ls_signal_audit"
    else:
        root = output/f"seed{seed}"/"listener"
        anchors, sparse, audit = root/"anchors", root/"paired", root/"ablation"
    policy_rows = {arm: read(sparse/f"{arm}.json") for arm in LS[2:]}
    interventions = {mode: read(audit/f"{mode}.json") for mode in ("zero", "shuffle")}
    rows = []
    for i in range(WORLDS):
        files = read(anchors/f"{i:03}.json")
        rows.append(dict(zero=files["zero"], full=files["full"],
                         **{arm: values[i] for arm, values in policy_rows.items()},
                         **{f"signal_{mode}": values[i] for mode, values in interventions.items()}))
    return rows


def tabulate(data, world_name, keys):
    rows, units = [], []
    for seed in SEEDS:
        outcomes = data[seed]
        with_initial = [len({entry["initial"] for entry in row.values()}) == 1 for row in outcomes]
        if len(outcomes) != WORLDS or not all(with_initial):
            raise ValueError(f"Unpaired locked starts in {world_name} seed {seed}")
        if seed != SEEDS[0]:
            assert all(a["zero"]["initial"] == b["zero"]["initial"]
                       for a, b in zip(outcomes, data[SEEDS[0]]))
        for arm in outcomes[0]:
            games = [episode[arm] for episode in outcomes]
            # Native DOP rollout files store the bytes for complete packets.
            # The frozen gate broadcasts 16 FP16 signals in every team step.
            broadcast = LISTENER_SIGNAL_BYTES if world_name == "listener" and arm in (
                "signaling_gate", "signal_zero", "signal_shuffle") else 0
            met = {key: sum(game[key] for game in games) for key in keys}
            met["mean_return"] = float(np.mean([game["score"] for game in games]))
            met["bytes_per_team_step"] = broadcast+sum(game["bytes"] for game in games)/sum(
                game["steps"] for game in games)
            rows.append(dict(seed=seed, method=arm, **met))
            for index, game in enumerate(games):
                units.append(dict(seed=seed, method=arm, world=index, fingerprint=game["initial"],
                                  return_=game["score"], bytes=game["bytes"]+broadcast*game["steps"],
                                  steps=game["steps"],
                                  **{key: game[key] for key in keys}))
    return rows, units


def stats(values):
    return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))


def ci(values):
    values = np.asarray(values)
    if len(values) != len(SEEDS):
        raise ValueError("The confidence interval requires all three training seeds")
    center = stats(values)
    radius = T_95_DF2*center["sd"]/np.sqrt(len(SEEDS))
    return dict(mean=center["mean"], lower=center["mean"]-radius, upper=center["mean"]+radius,
                paired_seed_differences=values.tolist())


def summarize(rows, units, compare_to="signaling_gate"):
    arms = {arm: {r["seed"]: r for r in rows if r["method"] == arm}
            for arm in dict.fromkeys(r["method"] for r in rows)}
    values = {}
    reference = arms[compare_to]
    for arm, series in arms.items():
        values[arm] = dict(metrics={key: stats([series[seed][key] for seed in SEEDS]) for key in units})
        if arm != compare_to:
            values[arm][f"vs_{compare_to}"] = {key: ci([reference[seed][key]-series[seed][key] for seed in SEEDS])
                                               for key in units}
    return values


def curves(ref, output, scenario, arm, seed):
    if scenario == "listener":
        if seed == 17:
            base = ref/"../ls_native_dop_seed17" if arm in LS[:2] else ref/"listener"
        else:
            base = output/f"seed{seed}"/"listener"
        return rows_from_log(base/f"{arm}.log", "score" if arm in LS[:2] else "mean_return")
    if seed != 17:
        source = output/f"seed{seed}"/"pp"
        paths = {a: source/f"{a}.log" for a in PP}
    else:
        paths = dict(zero=ref/"../pp-zero.log", full500=ref/"../pp-full.log",
                     full800=ref/"full800.log", random2=ref/"../pp_warm_seed17/random2.log",
                     sms2=ref/"../pp_warm_seed17/sms2.log", tarmac=ref/"tarmac.log", t2mac=ref/"t2mac.log",
                     signaling_gate=ref/"../pp_homo_signal_seed17/signaling_gate.log")
    result = rows_from_log(paths[arm], "score")
    if arm not in PP[:2]:
        result[:, 0] += 500_000
    return result


def export_figures(summary, reference, output, dest, curve_reader=curves,
                   scenarios=(("pp", PP), ("listener", LS)), curriculum=False):
    settings()
    for scenario, arms in scenarios:
        fig, (trend, frontier) = plt.subplots(1, 2, figsize=(7.3, 3.95), layout="constrained",
                                             gridspec_kw={"width_ratios": (1.5, 1)})
        positions = []
        for arm in arms:
            lines = [curve_reader(reference, output, scenario, arm, seed) for seed in SEEDS]
            if any(len(x) < 2 for x in lines):
                raise ValueError(f"Missing convergence records for {scenario} {arm}")
            lower = max(x[0, 0] for x in lines)
            upper = min(x[-1, 0] for x in lines)
            grid = np.arange(np.ceil(lower/10_000)*10_000, upper+1, 10_000)
            values = np.array([np.interp(grid, x[:, 0], x[:, 1]) for x in lines])
            mean, sd = values.mean(0), values.std(0, ddof=1)
            color, _, style = STYLES[arm]
            trend.fill_between(grid/1e6, mean-sd, mean+sd, color=color, alpha=.10, lw=0)
            trend.plot(grid/1e6, mean, color=color, linewidth=1.15, linestyle=style)
            for step, center, spread, r17, r29, r43 in zip(grid, mean, sd, *values):
                positions.append(dict(method=arm, step=int(step), mean_return=center,
                                      sd=spread, seed17=r17, seed29=r29, seed43=r43))
        if scenario == "pp":
            trend.axvline(.5, color="#474C51", lw=.7, linestyle=":")
            trend.text(.51, .04, "Warm-start adaptation", transform=trend.get_xaxis_transform(), fontsize=7)
            if curriculum:
                trend.axvline(.1, color="#474C51", lw=.7, linestyle=":")
                trend.text(.105, .91, "Penalty restored for seeds 29 and 43",
                           transform=trend.get_xaxis_transform(), fontsize=6.4)
        trend.set(xlabel="Environment steps (millions)",
                  ylabel="Rollout return" if scenario == "pp" else "Development return")
        trend.set_title("a   Learning curves | mean ± s.d.", loc="left")
        points = {}
        for arm in arms:
            m = summary[scenario][arm]["metrics"]
            p, b = m["mean_return"], m["bytes_per_team_step"]
            points[arm] = dict(mean_return=p["mean"], return_std=p["sd"],
                               bytes_per_team_step=b["mean"], bytes_std=b["sd"])
        pareto(frontier, points, spread=True)
        frontier.set_title("b   Locked-test return and traffic", loc="left")
        handles = [Line2D([], [], color=color, marker=marker, linestyle=line, markersize=4.5,
                          linewidth=1.1, label=LABELS[arm])
                   for arm in arms for color, marker, line in (STYLES[arm],)]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=6.4)
        csv_file(dest/f"{scenario}_curve_source.csv", positions)
        save(fig, dest, f"{scenario}_training_and_pareto")


def table(data, arms, keys, titles, compare_to="signaling_gate"):
    name = "05" if compare_to == "signaling_gate" else NAME[compare_to]
    headers = ["方法", *titles, f"{name} − 该组回报［配对 95% CI］",
               f"{name} − 该组完成数［配对 95% CI］"]
    out = ["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]+["---:"]*(len(headers)-1))+" |"]
    for arm in arms:
        stats_by_key = data[arm]["metrics"]
        contrast = data[arm].get(f"vs_{compare_to}")
        cells = [NAME[arm], *[spread(stats_by_key[key]) for key in keys]]
        cells += [interval(contrast[key]) if contrast else "—" for key in ("mean_return", keys[0])]
        out.append("| "+" | ".join(cells)+" |")
    return "\n".join(out)


def spread(r):
    return f"{r['mean']:.2f} ± {r['sd']:.2f}"


def interval(r):
    return f"{r['mean']:+.2f} [{r['lower']:+.2f}, {r['upper']:+.2f}]"


def document(summary, out, limits):
    pp, ls = summary["pp"], summary["listener"]
    pp_keys = ("captured", "won", "mean_return", "bytes_per_team_step")
    ls_keys = ("won", "matched", "mean_return", "bytes_per_team_step")
    pp_titles = ("抓捕数 /512", "四只全抓 /128", "平均回报／局", "字节／团队步")
    ls_titles = ("四人全到 /128", "单人到达 /512", "平均回报／局", "字节／团队步")
    text = [
        "# 论文 05 · 三种子正式实验",
        "训练种子为 17、29 和 43。各环境每个方法使用同一批 128 个固定初态。"
        "表中为三种子均值 ± 样本标准差。配对差先在每一训练种子内对齐开局汇总，再用三个配对"
        "种子差计算自由度为 2 的双侧 t 区间。区间以训练种子为统计单位。"
        "完成数在捕食中指每批捕获的猎物，在 Listener–Speaker 中指四人全到的局数。",
        "## 同质捕食主表", table(pp, PP, pp_keys, pp_titles),
        "## Listener–Speaker DOP 主表", table(ls, LS, ls_keys, ls_titles),
        "## 同质捕食短信号置零", table(pp, ("signaling_gate", "signal_zero"), pp_keys, pp_titles),
        "## Listener–Speaker 短信号消融",
        table(ls, ("signaling_gate", "signal_zero", "signal_shuffle"), ls_keys, ls_titles),
        "## 通信上限核对",
        ("以下组的锁定评测平均载荷超过对应上限。\n\n"+
         "\n".join(f"- {r['scenario']} · seed{r['seed']} · {NAME[r['method']]} · "
                   f"{r['bytes_per_team_step']:.2f} B／团队步（上限 {r['limit']}）" for r in limits))
        if limits else "两种环境的所有稀疏主对照都符合各自的平均通信上限。",
        "## 图和源数据",
        "- 捕食图使用实际训练 rollout，分界线为 50 万步公共底座。Listener–Speaker 图使用训练中的独立开发评测。",
        "- 左图的阴影为三个训练种子的均值 ± 1 个样本标准差。相同训练阶段只在三种子记录重叠的步数范围内插值。",
        "- 右图使用 128 个锁定开局的终局指标，误差线为种子间标准差，虚线连接实测均值的非支配点。",
        "- 汇总表、逐开局 CSV 和画图使用的对齐曲线 CSV 同目录保存。",
    ]
    (out/"三种子正式实验.md").write_text("\n\n".join(text)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("seed17_reference", type=Path)
    a = p.parse_args()
    dest = a.output/"final"
    dest.mkdir(exist_ok=True)
    summary, limits = {}, []
    for env, loader, counts in (("pp", pp_rounds, ("captured", "won")),
                                ("listener", ls_rounds, ("won", "matched"))):
        data = {seed: loader(a.output, a.seed17_reference, seed) for seed in SEEDS}
        per_seed, per_start = tabulate(data, env, counts)
        csv_file(dest/f"{env}_per_seed.csv", per_seed)
        csv_file(dest/f"{env}_locked_episodes.csv", per_start)
        summary[env] = summarize(per_seed, (*counts, "mean_return", "bytes_per_team_step"))
        compared = PP[3:] if env == "pp" else LS[2:]
        limit = 384 if env == "pp" else 64
        limits.extend(dict(scenario=env, limit=limit, **row) for row in per_seed
                      if row["method"] in compared and row["bytes_per_team_step"] > limit+1e-8)
    json_file(dest/"summary.json", dict(seeds=SEEDS, starts_per_seed=WORLDS, budget_exceptions=limits, **summary))
    document(summary, dest, limits)
    export_figures(summary, a.seed17_reference, a.output, dest)


if __name__ == "__main__":
    main()
