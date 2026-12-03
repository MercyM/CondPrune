"""Export the CondPrune follow-up using only completed, protocol-matched runs."""

import argparse
from pathlib import Path

import summarize_final_multiseed as common
from plot_native_listener_seed17 import LABELS, STYLES, read, rows_from_log


PRUNE = "condprune"
PP_ARMS = (*common.PP[:-1], PRUNE)
LS_ARMS = (*common.LS, PRUNE)
PP_COUNTS = ("captured", "won")
LS_COUNTS = ("won", "matched")
TRAFFIC = ("mean_return", "bytes_per_team_step")


def curves(ref, output, scenario, arm, seed):
    historical = ref/"final_multiseed"
    if scenario == "listener":
        if arm != PRUNE:
            return common.curves(ref, historical, scenario, arm, seed)
        return rows_from_log(output/f"ls-{seed}/condprune.log", "mean_return")
    if (seed == 17 and arm != PRUNE) or arm == "zero":
        return common.curves(ref, historical, scenario, arm, seed)
    data = rows_from_log(output/f"pp-{seed}"/f"{arm}.log", "score")
    if arm != "full500":
        data[:, 0] += 500_000
    return data


def listener_rows(ref, output, seed):
    existing = common.ls_rounds(ref/"final_multiseed", ref, seed)
    root = output/f"ls-{seed}"
    checkpoint = read(root/"condprune/done.json")
    assert checkpoint["steps"] == 2_005_200
    current = read(root/"paired/condprune.json")
    assert len(current) == len(existing) == 128
    for row, extra in zip(existing, current):
        row[PRUNE] = extra
    return [{arm: row[arm] for arm in LS_ARMS} for row in existing]


def pp_rows(ref, output, seed):
    base = output/f"pp-{seed}"
    previous = common.pp_rounds(ref/"final_multiseed", ref, seed)
    rows = []
    for i, row in enumerate(previous):
        name = f"{i:03}.json"
        new = read(base/"paired"/name)
        if seed != 17:
            new.update(read(base/"screen"/name))
        merged = {**row, **new}
        rows.append({arm: merged[arm] for arm in PP_ARMS})
    return rows


def process(data, scenario, counts, dest, budget):
    stats, units = common.tabulate(data, scenario, counts)
    common.csv_file(dest/f"{scenario}_per_seed.csv", stats)
    common.csv_file(dest/f"{scenario}_locked_episodes.csv", units)
    exceptions = [{**r, "limit": budget} for r in stats
                  if r["method"] == PRUNE and r["bytes_per_team_step"] > budget+1e-8]
    return common.summarize(stats, (*counts, *TRAFFIC), compare_to=PRUNE), exceptions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reference", type=Path)
    a = p.parse_args()
    dest = a.output/"final"
    dest.mkdir(exist_ok=True)
    LABELS[PRUNE] = common.NAME[PRUNE] = "CondPrune"
    STYLES[PRUNE] = ("#854066", "*", "-")
    STYLES["signaling_gate"] = ("#A86975", "v", "--")
    screens = {seed: read(a.output/f"pp-{seed}/screen/result.json") for seed in (29, 43)}
    pp_ready = all(x["passed"] for x in screens.values())
    ls = {seed: listener_rows(a.reference, a.output, seed) for seed in common.SEEDS}
    results, exceptions = {}, {}
    results["listener"], exceptions["listener"] = process(ls, "listener", LS_COUNTS, dest, 32)
    plots = [("listener", LS_ARMS)]
    pp = None
    if pp_ready:
        pp = {seed: pp_rows(a.reference, a.output, seed) for seed in common.SEEDS}
        results["pp"], exceptions["pp"] = process(pp, "pp", PP_COUNTS, dest, 320)
        plots.append(("pp", PP_ARMS))
    available_pp = {seed: read(a.output/f"pp-{seed}/paired/result.json")["arms"][PRUNE]
                    for seed in common.SEEDS if (a.output/f"pp-{seed}/paired/result.json").exists()}
    common.json_file(dest/"summary.json", dict(seeds=common.SEEDS, pp_screens=screens,
                                             pp_condprune_by_seed=available_pp, budget_exceptions=exceptions,
                                             **results))
    lines = [
        "# 论文 05 · CondPrune 收官补跑",
        "三个训练种子均在同一批 128 个锁定初态评测。表格给出均值 ± 样本标准差。"
        "配对区间先计算每个训练种子的配对回报或完成数之差，再用三个差值计算双侧 t 型 95% CI。",
        "## Listener–Speaker DOP",
        common.table(results["listener"], LS_ARMS, (*LS_COUNTS, *TRAFFIC),
                     ("四人全到 /128", "单人到达 /512", "平均回报／局", "字节／团队步"), compare_to=PRUNE),
        "只有 CondPrune 从零补训。表中其他行来自此前相同协议的三个种子。"
        "CondPrune 的推理预算目标为每听者平均一份 8 字节完整坐标，团队上限为每步 32 字节。",
        "## 同质捕食底座质检",
        "| 训练种子 | 标准惩罚下的抓捕数 /512 | 预定门槛 | 结果 |\n|---|---:|---:|---|\n"
        + "\n".join(f"| {seed} | {r['arms']['full500']['captured']} | 100 | {'通过' if r['passed'] else '止步底座'} |"
                    for seed, r in screens.items()),
        "seed29 与 seed43 在前 10 万条训练转换中使用零误抓惩罚，之后恢复 −0.5。筛查与各续训组的"
        "终局评测都用标准惩罚。seed17 复用此前全程采用 −0.5 惩罚的底座，结论适用于此混合底座协议。",
    ]
    if pp_ready:
        lines.extend(["## 同质捕食",
                      common.table(results["pp"], PP_ARMS, (*PP_COUNTS, *TRAFFIC),
                                   ("抓捕数 /512", "四只全抓 /128", "平均回报／局", "字节／团队步"),
                                   compare_to=PRUNE),
                      "CondPrune 的平均预算上限取 320 字节。种子 17 的对应基线和各种子的零通信来自历史记录，"
                      "其余续训组从各自种子通过质检的同一全通信检查点开始。"])
    else:
        lines.extend(["## 同质捕食已完成的 CondPrune 权重",
                      "| 种子 | 抓捕数 /512 | 四只全抓 /128 | 回报 | 字节／团队步 |\n"
                      "|---|---:|---:|---:|---:|\n" +
                      "\n".join(f"| {seed} | {r['captured']} | {r['won']} | {r['mean_return']:.2f} | "
                                f"{r['bytes_per_team_step']:.2f} |" for seed, r in available_pp.items()),
                      "未通过预定门槛的种子止步于底座。三种子主表和学习曲线需要全部对应策略的数据。"])
    limits = [f"- {kind} · seed{r['seed']} · {r['bytes_per_team_step']:.2f} 字节／团队步（上限 {r['limit']}）"
              for kind, entries in exceptions.items() for r in entries]
    if limits:
        lines.extend(["## 超预算记录", "\n".join(limits)])
    lines.append("学习曲线采用训练期间的记录。阴影与终局误差线均为三个训练种子的样本标准差。"
                 "捕食学习曲线的前期回报按标准 −0.5 计量以便跨阶段解读。")
    (dest/"CondPrune报告.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
    common.export_figures(results, a.reference, a.output, dest, curves, tuple(plots), curriculum=True)


if __name__ == "__main__":
    main()
