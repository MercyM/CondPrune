"""Render only verified, completed SMACv2 paired comparisons."""
import gzip
import json
from collections import Counter
from pathlib import Path


def write_report(path, lines):
    temp = path.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf8")
    temp.replace(path)


def seed_report(work, phase=None):
    s = json.loads((work / "seed_summary.json").read_text())
    seed, n = s["seed"], s["n"]
    totals = s["totals"]
    assert n == 256 and sum(s[k] for k in ("p05_only","sms_only","both_win","both_lose")) == n
    title = f"阶段结果 · 种子 {seed} 的 {phase['steps']:,} 步检查点" if phase else f"种子 {seed} 的同预算第二伙伴对照"
    checkpoint = "共用同一阶段权重" if phase else "相同最终检查点"
    lines = [f"# {title}", "",
             f"{checkpoint}，{n} 对预先固定的场景。05 相对 SMS 的胜率差为 {s['win_difference_pp']:+.2f} 个百分点。"
             f"05 独赢 {s['p05_only']} 场，SMS 独赢 {s['sms_only']} 场，同胜 {s['both_win']} 场，同负 {s['both_lose']} 场。",
             "", "| 实际部署方法 | 胜场 | 平均团队回报 | B / 团队步 | B / 回合 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    names = {"sms":"SMS","p05":"05"}
    for arm, name in names.items():
        t = totals[arm]
        lines.append(f"| {name} | {t['wins']}/{n} | {t['mean_return']:.3f} | {t['bytes_per_team_step']:.2f} | {t['bytes_per_episode']:.1f} |")
    if phase:
        gain = s["p05_only"] - s["sms_only"]
        verdict = (f"05 多赢了 {gain} 局。" if gain > 0 else
                   f"05 少赢了 {-gain} 局，这次选择伙伴的规则使胜场减少。" if gain < 0 else
                   "两种问法的总胜场持平。")
        lines.extend(["", verdict + f" 这是一个训练种子的阶段结果。平均每局团队回报差为 {totals['p05']['mean_return']-totals['sms']['mean_return']:+.3f}。",
                      f"权重 SHA-256 为 `{phase['agent_sha256']}`。场景编号从 0 开始。"])
        for arm, other, name in (("p05","sms","05"),("sms","p05","SMS")):
            ids = [str(r["scenario"]) for r in s["pairs"] if r[arm+"_win"] and not r[other+"_win"]]
            lines.append(f"- 仅 {name} 赢的场景（{len(ids)} 局）："+("、".join(ids) if ids else "无"))
        lines.extend(["", "双方沿用同一版 SMS 训练权重。这项比较本身不能判定标签错位使哪一局改变了胜负。"])
    lines.extend(["", "每个存活接收者每步最多接收两条 32 B 回复。每回合载荷取决于实际轨迹和可见队友。", "",
                  "## 在同一观测上换伙伴后，动作是否改变", "",
                  "| 轨迹由谁执行 | 该步动作机会 | 可换边的接收者步 | 两种规则选不同伙伴 | 接收者动作不同 |",
                  "| --- | --- | ---: | ---: | ---: |"])
    groups = {"heal":"可治疗","attack":"可攻击","neither":"无合法攻击或治疗目标"}
    for arm,name in names.items():
        counts = s["by_opportunity"].get(arm,{})
        for key, label in groups.items():
            values = counts.get(key,{})
            lines.append(f"| {name} | {label} | {values.get('eligible',0)} | {values.get('changed_partners',0)} | {values.get('changed_actions',0)} |")
    changes, actions = Counter(), Counter()
    examples = {}
    with gzip.open(work/"changed_partners.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            e = json.loads(line)
            key = (e["scenario"], e["trajectory"])
            changes[key] += 1
            moved = e["sms_action"] != e["p05_action"]
            actions[key] += int(moved)
            examples.setdefault((e["trajectory"],e["opportunity"],moved), e)
    for arm in names:
        assert sum(v for (i,a),v in changes.items() if a == arm) == totals[arm].get("changed_partners",0)
        assert sum(v for (i,a),v in actions.items() if a == arm) == totals[arm].get("changed_actions",0)
    lines.extend(["", "每项是一个接收者在一个决策步的比较。同一状态下分别重算 SMS 与 05 的动作。回合胜负按两种规则各自实际部署的结果计算。", "",
                  "逐步明细包含状态摘要、接收者、第一伙伴、两个第二伙伴、合法动作机会和两个动作编号。[全部换边事件](changed_partners.jsonl.gz)"])
    if examples:
        lines.extend(["", "每种轨迹、动作机会和动作是否改变的组合，列出日志中首次出现的换边。编号从 0 开始。", "",
                      "| 轨迹 | 场景 | 步 | 接收者 | 动作机会 | 第一伙伴 | 第二伙伴 SMS → 05 | 动作 SMS → 05 |",
                      "| --- | ---: | ---: | ---: | --- | ---: | --- | --- |"])
        for (arm,grp,_),e in sorted(examples.items()):
            lines.append(f"| {names[arm]} | {e['scenario']} | {e['step']} | {e['receiver']} | {groups[grp]} | {e['first']} | {e['sms_second']} → {e['p05_second']} | {e['sms_action']} → {e['p05_action']} |")
    lines.extend(["","## 逐场景结果","", "换伙伴和改动作两列分别按 SMS 轨迹 / 05 轨迹计数。","","| 场景 | 换伙伴 | 改动作 | SMS 胜 | 05 胜 | 团队回报差（05 减 SMS） |",
                  "| ---: | --- | --- | ---: | ---: | ---: |"])
    for r in s["pairs"]:
        i=r["scenario"]
        lines.append(f"| {i} | {changes[i,'sms']} / {changes[i,'p05']} | {actions[i,'sms']} / {actions[i,'p05']} | {int(r['sms_win'])} | {int(r['p05_win'])} | {r['return_delta']:+.3f} |")
    write_report(work/("阶段结果.md" if phase else "实验结果.md"), lines)


def aggregate_report(results):
    report = json.loads((results/"main_comparison.json").read_text())
    lo, hi = report["ci95_pp"]
    lines = ["# SMACv2 五种子同预算对照", "",
             f"五份独立最终模型，每份评测 256 对场景。05 相对 SMS 的平均胜率差为 {report['mean_pp']:+.2f} 个百分点，种子级配对差的 95% t 区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。",
             "", "| 种子 | SMS 胜场 | 05 胜场 | 胜率差（百分点） | 同状态换伙伴（SMS / 05 轨迹） | 同状态改动作（SMS / 05 轨迹） |",
             "| --- | ---: | ---: | ---: | --- | --- |"]
    for seed in report["seeds"]:
        s=json.loads((results/f"compare{seed}"/"seed_summary.json").read_text())
        a,b=s["totals"]["sms"],s["totals"]["p05"]
        lines.append(f"| [{seed}](compare{seed}/实验结果.md) | {a['wins']} | {b['wins']} | {s['win_difference_pp']:+.2f} | {a.get('changed_partners',0)} / {b.get('changed_partners',0)} | {a.get('changed_actions',0)} / {b.get('changed_actions',0)} |")
    write_report(results/"五种子正式结果.md", lines)
