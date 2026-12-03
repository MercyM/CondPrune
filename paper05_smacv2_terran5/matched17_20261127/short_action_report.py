"""Report paired, greedy SMACv2 development curves for the short action-network run."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def plot_curve(root, values, titles, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    colors = {"sms": "#6F577E", "plain": "#72777D", "p05": "#006B69"}
    for arm, marker in zip(titles, ("s", "^", "o")):
        series = np.stack([values[arm, step].mean(0) for step in points])
        for idx, ax in enumerate(axes):
            ax.plot(points, series[:, idx] * (48 if idx == 0 else 1), marker=marker,
                    color=colors[arm], label=titles[arm], linestyle="--" if arm=="plain" else "-")
    for ax, label in zip(axes, ("48 局中赢了几局", "每局平均游戏得分")):
        ax.set(xlabel="新增训练环境步", ylabel=label, xticks=points)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(root/"短程学习曲线.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    root = args.root
    points = (0, 2048, 4096, 6144)
    titles = {"sms": "SMS＋消息差值动作层", "plain": "05＋普通动作层", "p05": "05＋消息差值动作层"}
    worlds = [json.loads((root / f"eval_{i:03}.json").read_text()) for i in range(48)]
    values = {}
    lines = ["# 星际五对五短程学习曲线", "",
             "每一列都用同一批 48 个开发开局重新打完整场，报告胜场和每局平均游戏得分。训练选动作时采样，评测时选择得分最高的合法动作。", "",
             "| 伙伴选择和动作机制 | 新增 0 步 | 2,048 步 | 4,096 步 | 6,144 步 | 每千步胜率变化 | 每千步得分变化 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for world in worlds:
        assert len({v["initial"] for v in world.values()}) == 1
        assert world["plain_0"] == world["p05_0"]
    assert len({w["sms_0"]["initial"] for w in worlds}) == 48
    rng = np.random.default_rng(1719)
    draws = rng.integers(48, size=(20000, 48))

    def interval(d):
        return np.quantile(d[draws].mean(1), [.025, .975], axis=0)

    with (root / "curve.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["arm", "training_steps", "test_wins", "n", "win_rate", "mean_return",
                      "mean_delta_win_per_1000_steps_since_previous", "mean_delta_return_per_1000_steps_since_previous"])
        for arm, title in titles.items():
            cells = []
            previous = None
            for step in points:
                items = [w[f"{arm}_{step}"] for w in worlds]
                data = np.array([[r["won"], r["score"]] for r in items])
                assert np.isfinite(data).all()
                values[arm, step] = data
                win, score = data.mean(0)
                delta = ("", "") if previous is None else (data-previous).mean(0)/2.048
                out.writerow([arm, step, int(data[:,0].sum()), len(data), win, score, *delta])
                cells.append(f"{int(data[:,0].sum())} 胜 / {score:.3f} 分")
                previous = data
            slope = (values[arm,6144]-values[arm,0]).mean(0)/6.144
            lines.append("| " + " | ".join([title, *cells, f"{100*slope[0]:+.2f} 个百分点", f"{slope[1]:+.3f} 分"]) + " |")

    wins = [int(values["p05", step][:,0].sum()) for step in points]
    sms_final = int(values["sms",6144][:,0].sum())
    plain_final = int(values["plain",6144][:,0].sum())
    lines[2:2] = [f"按新增训练步数从少到多，新 05 在相同的 48 场中分别赢了 {'、'.join(map(str,wins))} 场。最后一个存档，普通动作层 05 赢了 {plain_final} 场，同样改动作层的 SMS 赢了 {sms_final} 场。", ""]
    if args.plot:
        plot_curve(root, values, titles, points)
    if (root/"短程学习曲线.png").exists():
        lines += ["", "![同一批开局的胜场和得分](短程学习曲线.png)"]
    lines += ["", "每千步变化取终点减起点，除以 6.144。每一段 2,048 步的斜率另存于 curve.csv。以下区间按开局配对重抽样 20,000 次，仅反映这一训练种子下开局的波动。",""]
    diffs = {
        "新 05 终点相对自身起点": values["p05",6144]-values["p05",0],
        "新 05 终点相对普通动作层 05": values["p05",6144]-values["plain",6144],
        "新 05 终点相对同样升级动作层的 SMS": values["p05",6144]-values["sms",6144],
        "新 05 的起终点增幅减去 SMS 的起终点增幅": (values["p05",6144]-values["p05",0])-(values["sms",6144]-values["sms",0]),
    }
    for title, d in diffs.items():
        win, score = d.mean(0)
        lo, hi = interval(d)
        lines.append(f"- {title}。胜率差 {100*win:+.2f} 个百分点，95% 区间 [{100*lo[0]:+.2f}, {100*hi[0]:+.2f}]；平均得分差 {score:+.3f}，95% 区间 [{lo[1]:+.3f}, {hi[1]:+.3f}]。")
    if (root / "confirm_000.json").exists():
        confirm = [json.loads((root / f"confirm_{i:03}.json").read_text()) for i in range(64)]
        assert all(len({r["initial"] for r in world.values()})==1 for world in confirm)
        hashes = {w["sms_0"]["initial"] for w in confirm}
        assert len(hashes)==64 and hashes.isdisjoint({w["sms_0"]["initial"] for w in worlds})
        lines += ["","## 选定存档后的独立复核","",
                  "开发组 2,048 和 4,096 步胜场并列，4,096 步平均得分更高。固定 4,096 步存档，用 130000–130063 的 64 个新开局比较；两组各自的起点也重打一次。","","| 方法 | 胜场 / 64 | 平均得分 |","|---|---:|---:|"]
        check = {}
        for name in ("sms","p05"):
            for step in (0,4096):
                a = np.array([[w[f"{name}_{step}"]["won"], w[f"{name}_{step}"]["score"]] for w in confirm])
                check[name,step] = a
                lines.append(f'| {titles[name]}，新增 {step:,} 步 | {int(a[:,0].sum())} | {a[:,1].mean():.3f} |')
        draws64 = rng.integers(64, size=(20000, 64))
        check_wins = [int(check[key][:,0].sum()) for key in (("p05",0),("p05",4096),("sms",4096))]
        note = f"在另外 64 个开局复核时，05 从 {check_wins[0]} 胜变为 {check_wins[1]} 胜；同训练预算的 SMS 为 {check_wins[2]} 胜。"
        if check_wins[1]<check_wins[0] and check["p05",4096][:,1].mean()<check["p05",0][:,1].mean():
            note += "开发曲线上的上升没有重现，当前结果不足以支持延长该配置的训练。"
        lines[2:2] = [note, ""]
        lines.append("")
        for label, d in (("05 相对自身起点", check["p05",4096]-check["p05",0]),
                         ("05 相对同样训练到 4,096 步的 SMS", check["p05",4096]-check["sms",4096])):
            lo,hi = np.quantile(d[draws64].mean(1),[.025,.975],axis=0)
            win,score = d.mean(0)
            lines.append(f"- {label}。胜率差 {100*win:+.2f} 个百分点，配对 95% 区间 [{100*lo[0]:+.2f}, {100*hi[0]:+.2f}]；得分差 {score:+.3f}，区间 [{lo[1]:+.3f}, {hi[1]:+.3f}]。")
    lines += ["","## 本轮实际改动","",
        "三组共用种子 17 已校正的 2,021,316 步骨干，保留上一轮各自的选人评分器和消息编码器。每名队员每步最多收两条 32 字节回复。环境、敌方规则、奖赏和地图分布相同。旧动作层在本轮使用非循环分支，用自己的观察和实际收到的两条回复算出 11 个动作分数。",
        "新增的小网络为 127 维输入 → 64 个 tanh 单元 → 11 个动作修正值。普通组用完整输入算一次修正；消息差值组用同一网络算两次，完整输入的结果减去只保留第一条回复的结果，再加回旧动作分数。两次计算共享参数。没有第二条回复时差值为零。起始输出层全零，三个模型都从各自原策略的动作分数出发。三组动作层参数量相同；差值组两次前向的 11 个输出偏置相消，不能学习一个与第二条消息无关的共同动作偏好，计算也比普通组多一次。",
        "每组在线与环境交互 6,144 步。每 512 步做一次 PPO 更新，每批过 3 轮，Adam 学习率 0.0005，裁剪比 0.2，熵系数 0.005，GAE 系数 0.95，折扣 0.99。另有同容量的价值网络用于估计团队后续得分、降低训练波动。训练轨迹随策略而异，每组环境步数和更新次数相同。",
        "开发开局使用 120000–120047 作为环境构造种子，逐个核对初始状态哈希。旧的 256 个评测开局未用于本轮调参。短程斜率只描述这 6,144 步，不预测长程结果。单一训练种子与 48 个开发开局不足以对总体胜率定论。","","[逐阶段统计](curve.csv) · [运行代码](../../short_action.py)"]
    (root/"短程结果.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
