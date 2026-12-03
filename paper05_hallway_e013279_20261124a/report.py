import json
from pathlib import Path


def paired_state_table(directory, summary):
    episodes = json.loads((Path(directory) / "episodes.json").read_text(encoding="utf8"))
    sms = {tuple(r["start"]): r for r in episodes["sms_budget"]}
    p05 = {tuple(r["start"]): r for r in episodes["p05_budget"]}
    expected = {tuple(r["start"]): r for r in summary["paired"]}
    assert sms.keys() == p05.keys() == expected.keys() and len(sms) == 12
    table = [
        "| 初始位置（0 至 3 号智能体） | 更换第二伙伴的接收者（旧 → 新） | 首步动作有变化的接收者（旧 → 新） | SMS 回报 | 05 回报 | 回报差 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for state in sorted(sms):
        baseline, variant = sms[state], p05[state]
        old, new = baseline["trajectory"][0], variant["trajectory"][0]
        changes = []
        for field in ("second", "actions"):
            changes.append([f"{i} 号（{x} → {y}）" for i, (x, y) in
                            enumerate(zip(old[field], new[field])) if x != y])
        edges, actions = changes
        delta = variant["reward"] - baseline["reward"]
        assert len(edges) == expected[state]["changed_receivers"]
        assert len(actions) == expected[state]["changed_actions"]
        assert delta == expected[state]["return_delta"]
        if not edges:
            assert not actions and delta == 0
        table.append(f'| {state} | {"、".join(edges) or "无"} | {"、".join(actions) or "无"} | '
                     f'{baseline["reward"]} | {variant["reward"]} | {delta:+d} |')
    return "\n".join(table)


def write_report(directory, summary, interventions, pilot):
    metrics = summary["metrics"]
    pairs = summary["paired"]
    changed = sum(row["changed_receivers"] for row in pairs)
    actions = sum(row["changed_actions"] for row in pairs)
    swap_cases = sum(row["changed_receivers"] > 0 for row in pairs)
    effects = [row["return_delta"] for row in pairs]
    decisive = [r for r in interventions if len(set(r["returns"].values())) > 1]
    # Count distinct local contexts where changing only the observed first payload
    # leads the fitted selector to pick different second partners.
    choices = {}
    for r in interventions:
        key = (r["receiver"],tuple(r["local_obs"]))
        choices.setdefault(key, set()).add(r["p05"])
    conditional = sum(len(c)>1 for c in choices.values())
    example = next((r for r in interventions if r["sms"] != r["p05"]), None)
    if example:
        detail = (f'以初始位置 {example["start"]} 为例，编号 {example["receiver"]} 的接收者先收到'
                  f' {example["first"]} 的消息，SMS 随后选 {example["sms"]}，05 选 {example["p05"]}。'
                  f'单独强制这两种选择后，团队终局回报分别为 {example["returns"][example["sms"]]}'
                  f' 和 {example["returns"][example["p05"]]}。编号从 0 开始。')
    else:
        detail = '这批留出状态中，两种规则的首步选择全部相同。'
    rows = []
    names = {"fullcomm":"原生 FullComm","sms":"原生 SMS","sms_budget":"SMS 等预算","p05_budget":"05 等预算"}
    for method, name in names.items():
        m = metrics[method]
        rows.append(f'| {name} | {m["wins"]}/{m["n"]} | {m["mean_return"]:.4f} | {m["messages_per_step"]:.3f} | {m["bytes_per_step"]:.2f} | {m["bytes_per_episode"]:.2f} |')
    title = "短程验证" if pilot else "官方训练预算"
    timing = "计划训练 20,000 步，SMS 从 3,000 步开始使用选择器。" if pilot else "计划训练 2,005,000 步，SMS 从 300,000 步开始使用选择器。"
    text = f"""# Hallway {title}实验结果

{timing} 实际完成 SMS {summary["training_steps"]["sms"]:,} 步、FullComm {summary["training_steps"]["fullcomm"]:,} 步，两个模型均使用训练种子 17。每个环境步最多有 12 条非自环有向消息。

| 方法 | 同步成功数 / 初始状态数 | 平均团队回报 | 消息 / 步 | 有效载荷 B / 步 | 有效载荷 B / 回合 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

前两行分别使用各自的最终模型，穷举全部 36 种等概率初始位置。后两行共享同一 SMS 模型，在相同的 12 种留出初始位置上配对评测。每个回合成功的回报为 1，其余为 0。每条实际送入动作网络的消息有 8 个 float32，共 32 B。每步指标按总量除以总有效步数计算，每回合指标包含该策略实际走过的所有步。计数范围为逻辑消息的有效载荷，进程间通信、寻址和请求开销未测量。

## 固定预算下的第二伙伴

四个接收者均先接收固定邻居的消息，再从余下两人中选一人。两组每个执行步均传送 8 条有向消息，即 256 B。05 仅在初始决策使用条件估值，此后两组均沿用 SMS 等预算规则。48 次首步伙伴选择中有 {changed} 次换边，涉及 {swap_cases}/12 个初始状态，{actions} 次接收者动作随之改变。按整队部署的配对回报计算，05 胜 {effects.count(1)}、平 {effects.count(0)}、负 {effects.count(-1)}。

在 24 个拟合初始状态上，以其余三个接收者固定为 SMS 选择，分别强制候选伙伴后按同一策略滚动到终局。96 对训练标签中有 {summary["fit_non_tie_labels"]} 对回报不同。按接收者编号、自身观测和已收首条消息对标签作等权平均，优势为零或未见的输入沿用 SMS。测试中有 {summary["heldout_covered"]}/48 个接收者输入可从拟合集查到。基础 SMS 策略按官方训练机制接触整个环境分布，留出划分仅用于 05 估值拟合。

测试后逐接收者干预，48 对候选中有 {len(decisive)} 对改变终局回报。当其余接收者沿用 SMS 时，05 的选择相对 SMS 有 {sum(r["delta"]>0 for r in interventions)} 次受益、{sum(r["delta"]<0 for r in interventions)} 次受损。在测试所覆盖的 {len(choices)} 个“接收者编号和自身观测相同”的分组中，{conditional} 组随首条消息变化而选了不同的第二伙伴。原生 Hallway 三个动作始终可用，本实验能检验消息条件下的换边，对动作可用性改变的判断仍来自独立诊断场景。

{detail}

## 逐状态配对结果

编号从 0 开始。首条消息来自固定的下一号邻居（3 号的下一号为 0 号）。换边和动作列均按 SMS → 05 排列；回报为各策略实际运行至终局的团队得分。

{paired_state_table(directory, summary)}

单训练种子的回报只能描述本次检查点。逐回合收边、动作、奖励见 [episodes.json](episodes.json)，严格单边干预见 [heldout_interventions.json](heldout_interventions.json)，训练标签与划分见 [fit.json](fit.json)，计数、配对结果和权重摘要见 [summary.json](summary.json)。[官方控制器重放校验](replay_check.json) 列出核对通过的环境步数。
"""
    (Path(directory) / "实验结果.md").write_text(text, encoding="utf8")
