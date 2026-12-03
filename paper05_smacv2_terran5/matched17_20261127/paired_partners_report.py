"""Recompute the staged learning curve and interventions from individual SMACv2 runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results

    def read(name):
        return json.loads((root/name).read_text(encoding="utf-8"))

    train = read("training.json")
    stage = tuple(int(k) for k in train)
    collection = [read(f"train_{i:03}.json") for i in range(stage[-1])]
    rows = [r for game in collection for r in game["rows"]]
    seeds = len(collection)
    games = [read(f"test_{i:03}.json") for i in range(64)]
    assert len({r["sms"]["initial"] for r in games}) == 64
    assert all(len({v["initial"] for v in r.values()})==1 for r in games)
    assert {c["base"]["initial"] for c in collection}.isdisjoint({g["sms"]["initial"] for g in games})
    assert all(len(r["candidate_x"]) == len(r["anchor_x"]) == 124 for r in rows)
    assert all(r["replayed"] or (r["anchor_action"]==r["candidate_action"] and r["delta"]==0) for r in rows)
    assert len(rows) == train[str(seeds)]["pairs"]

    arms = {"sms":"校正后 SMS", "old05":"原 05", **{str(n):f"配对训练 05，{n} 个采集开局" for n in stage}}
    samples = {k:np.array([[r[k]["won"],r[k]["score"]] for r in games]) for k in arms}
    rng = np.random.default_rng(1725)
    draws = rng.integers(len(games),size=(20000,len(games)))

    def win_score(k):
        x = samples[k]
        return int(x[:,0].sum()), x[:,1].mean()

    n = str(seeds)
    win, mean = win_score(n)
    smsw, smss = win_score("sms")
    oldw, olds = win_score("old05")
    text = ["# SMACv2 同一帧换伙伴短程实验", "",
            f"在同一批 64 个新开局，采满 {seeds} 个训练开局的新版 05 赢了 {win} 局、平均得 {mean:.3f} 分。校正后 SMS 赢了 {smsw} 局、平均得 {smss:.3f} 分。原 05 赢了 {oldw} 局、平均得 {olds:.3f} 分。", "",
            "## 多采一批同帧对照，能不能多赢","",
            "| 规则 | 新增训练环境步 | 64 局胜场 | 每局平均游戏得分 | 训练策略每千步变化（胜率百分点 / 得分） |",
            "|---|---:|---:|---:|---:|"]
    prev = "sms"
    prev_steps = 0
    for k,label in arms.items():
        w,s = win_score(k)
        if k in train:
            steps = train[k]["env_steps"]
            dw,dr = (samples[k]-samples[prev]).mean(0)*1000/(steps-prev_steps)
            slope = f"{100*dw:+.2f} / {dr:+.3f}"
            prev,prev_steps = k,steps
        else:
            steps,slope = 0,"—"
        text.append(f"| {label} | {steps:,} | {w} | {s:.3f} | {slope} |")
    text += ["","表中 0 步指加载已有网络后，本轮额外采样为零。曲线的起点是校正后 SMS，因为未学习到足够的换人收益时，新规则沿用其伙伴。每个点重新用相同初始化训练一个评分网络，横轴是积累的仿真环境步数，包含重放前缀和替代分支。",""]
    for ref in ("sms","old05"):
        d = samples[n]-samples[ref]
        win,score = d.mean(0)
        lo,hi = np.quantile(d[draws].mean(1),[.025,.975],axis=0)
        text.append(f"- 新版相对{arms[ref]}的胜率差为 {100*win:+.2f} 个百分点，开局配对 95% 区间 [{100*lo[0]:+.2f}, {100*hi[0]:+.2f}]。平均得分差为 {score:+.3f}，区间 [{lo[1]:+.3f}, {hi[1]:+.3f}]。")
    text += ["","## 真换人以后发生了什么",""]
    full = train[n]
    text.append(f'共得到 {full["pairs"]:,} 对同帧记录，其中 {full["changed"]:,} 对改变了接收者的当步动作。{full["exact_replays"]:,} 个替代分支实际重打了整局并校验共同前缀。其余在两条线路采取完全相同的联合动作，且后续都回到同一个冻结策略，因此记零差。')
    can_change = full["available_changing"]
    total_candidates = can_change + full["available_same"]
    text.append(f'抽样之前枚举了 {total_candidates:,} 个“问另一位伙伴”的机会，其中 {can_change:,} 个能改变队员当前动作，占 {can_change/total_candidates:.1%}。')
    text.append(f'一次换人后，{full["positive"]} 对得分上升，{full["negative"]} 对下降。原来输、换人后赢的有 {full["loss_to_win"]} 对，原来赢、换人后输的有 {full["win_to_loss"]} 对。这个采集有意保留能改动作的例子，数量不能直接解释为自然状态下的胜率差。')
    def action_name(action):
        if action < 6:
            return ("无动作","停下","往北走","往南走","往东走","往西走")[action]
        return f"选择第 {action-5} 个目标槽"
    pivotal = next(((c["world"],r) for c in collection for r in c["rows"]
                    if not r["anchor_won"] and r["candidate_won"]), None)
    if pivotal is not None:
        world, row = pivotal
        text.append(f'例如种子 {140000+world} 的第 {row["step"]} 步（从 0 起数），'
                    f'{row["receiver"]} 号队员问 {row["anchor"]} 号时执行“{action_name(row["anchor_action"])}”，最后输了。'
                    f'同一帧改问 {row["candidate"]} 号后执行“{action_name(row["candidate_action"])}”，'
                    f'全队最后赢了，游戏得分差 {row["delta"]:+.3f}。这是一局的实际重放。')
    swaps = sum(r[n]["switches"] for r in games)
    effects = sum(r[n]["actions_changed"] for r in games)
    text.append(f"部署时，最新版在 64 局自己的轨迹上，相对同帧 SMS 共换了 {swaps:,} 次伙伴，其中 {effects:,} 次让接收队员改变了动作。")
    text += ["","## 本轮怎么训练","",
             "训练使用独立于旧评测的 140000 起始种子，评测使用 150000–150063。双方从同一个游戏随机种子启动，逐步核对干预之前的五人动作、奖赏及状态指纹。指纹包含环境状态、各队员局部观测、合法动作，以及双方单位的位置、血量和武器冷却。干预时只替换一名接收者的第二位伙伴，下一步起恢复经过标签校正的 SMS。",
             "沿 SMS 的轨迹每隔一步枚举可见的候选伙伴。在每个训练开局，随机抽至多一个会改变当步动作的替换和至多四个动作保持不变的替换。是否会改动作只用于采集和标签核验。部署时评分器看接收者的观测、首条回复、合法动作和候选人的可见属性，挑选第二位伙伴才收到他的回复。",
             "继续使用 124→64（ReLU）→1 的共享网络给每名候选打分，用两名候选的分差拟合两条分支最终得分之差。损失用 Huber（转折点 0.25），优化器用 AdamW（学习率 0.001，权重衰减 0.005），每个模型训练 36 轮。仅在新候选的预测增益超过 0.20 游戏分时才替换 SMS 候选。消息编码器、动作网络和两条消息预算沿用校正后的种子 17。终点为事前指定的 256 个采集开局，置信区间描述这一轮开局的不确定性。","","[复现代码](../../paired_partners.py) · [训练规模及同帧计数](training.json) · [逐局胜负与得分](learning_curve.csv)"]
    text += ["", "服务器从 `/home/zsh/Projects/paper05_smacv2_terran5/matched17_20261127` 运行。依赖已校正的 `sms/src`、`backbone/final/agent.th` 及两份 `paired/*/router.th`。收集和评测会跳过已有的完整单局文件。","","```sh",
             'export SC2PATH="$(realpath ../deps/StarCraftII)"',
             "../deps/venv/bin/python paired_partners.py all",
             "../deps/venv/bin/python paired_partners_report.py paired_partners_v1",
             "```"]
    with (root/"learning_curve.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed","initial_hash","arm","new_training_steps","won","score",
                         "episode_steps","bytes","partner_switches","actions_changed"])
        for i,g in enumerate(games):
            for k,r in g.items():
                writer.writerow([150000+i,r["initial"],k,train[k]["env_steps"] if k in train else 0,
                                 int(r["won"]),r["score"],r["steps"],r["bytes"],r["switches"],r["actions_changed"]])
    (root/"同帧换伙伴短程结果.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
