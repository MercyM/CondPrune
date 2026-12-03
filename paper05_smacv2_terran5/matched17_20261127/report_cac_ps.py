"""Summarize the locked-start evaluation and the value-gap diagnostics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def comparison(a,b,draws):
    diff = np.array([[int(r["won"])-int(s["won"]),r["score"]-s["score"]] for r,s in zip(a,b)])
    lo,hi = np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
    win,score = diff.mean(0)
    return int((diff[:,0]>0).sum()),int((diff[:,0]<0).sum()),100*win,100*lo[0],100*hi[0],score,lo[1],hi[1]


def diagnostic(rows, margin):
    spread = np.asarray([g for r in rows for g in r["gaps"]])
    top_gap = np.asarray([g for r in rows for g in r["top_gaps"]])
    resolved = sum(r["resolved_top"] for r in rows)
    assert resolved==int((top_gap>margin).sum())
    return dict(eligible=len(spread),any_clear=int((spread>margin).sum()),resolved=resolved,
                agreement=sum(r["top_matches"] for r in rows),
                could_change=sum(r["actions_can_change"] for r in rows),
                median=float(np.median(spread)) if len(spread) else None,
                p90=float(np.quantile(spread,.9)) if len(spread) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("sms_results",type=Path)
    m = parser.parse_args()
    out=m.run
    config=read(out/"config.json")
    n=256
    arms={"warmup":[],"final":[],"sms":[]}
    with (out/"256局配对结果.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["world","initial_hash","phase","win","team_return","steps","payload_bytes"])
        for i in range(n):
            sms = read(m.sms_results/f"world_{i:03}.json")["sms"]
            rows = {k:read(out/"paired_eval"/f"{k}_{i:03}.json") for k in ("warmup","final")}
            assert all(r["initial"]==sms["initial"] for r in rows.values())
            rows["sms"] = dict(sms,score=sms["team_return"])
            for k,r in rows.items():
                arms[k].append(r)
                writer.writerow([i,r["initial"],k,int(r["won"]),r["score"],r["steps"],r["bytes"]])
    # Reuse the existing logged SMS evaluation, validated on all initial-state hashes.
    assert len({r["initial"] for r in arms["sms"]})==n
    summaries = {key:read(path/"summary.json") for key,path in (("warmup",out/"warmup"),("final",out))}
    for key,path in (("warmup",out/"warmup"),("final",out)):
        assert hashlib.sha256((path/"checkpoint.th").read_bytes()).hexdigest()==summaries[key]["sha256"]
    warm_steps,final_steps=(summaries[k]["steps"] for k in ("warmup","final"))
    assert warm_steps>=200000 and final_steps>=220000
    wins={k:sum(r["won"] for r in v) for k,v in arms.items()}
    margin=config["model"]["rank_margin"]
    rows=["# CAC-PS 20 万步热身及同开局对照","",
          f'在同一批 {n} 个锁定开局上，热身版 CAC-PS 赢 {wins["warmup"]} 局，联合更新后的 CAC-PS 赢 {wins["final"]} 局，校正后 SMS 赢 {wins["sms"]} 局。',"",
          "| 方法 | 骨干环境步 | 胜场 / 256 | 胜率 | 平均游戏得分 | 通信有效载荷 B/团队步 |",
          "|---|---:|---:|---:|---:|---:|"]
    labels={"warmup":"CAC-PS 热身后随机选第二伙伴","final":"CAC-PS 联合更新后按评分选人","sms":"校正后 SMS"}
    for k in ("sms","warmup","final"):
        steps = 2021316 if k=="sms" else summaries[k]["steps"]
        avg = np.mean([r["score"] for r in arms[k]])
        payload=sum(r["bytes"] for r in arms[k])/sum(r["steps"] for r in arms[k])
        rows.append(f"| {labels[k]} | {steps:,} | {wins[k]} | {wins[k]/n:.2%} | {avg:.3f} | {payload:.2f} |")
    draws = np.random.default_rng(20261128).integers(n,size=(20000,n))
    rows.append("")
    for ref in ("warmup","sms"):
        a,b,d,lo,hi,dr,lrr,hrr=comparison(arms["final"],arms[ref],draws)
        rows.append(f"- 联合版与{labels[ref]}逐局配对。联合版独赢 {a} 局，对方独赢 {b} 局，胜率差 {d:+.2f} 个百分点，95% 区间 [{lo:+.2f}, {hi:+.2f}]。每局平均得分差 {dr:+.3f}，区间 [{lrr:+.3f}, {hrr:+.3f}]。")
    rows += ["","95% 区间按锁定开局配对重抽样，反映当前种子权重下的开局波动。校正后 SMS 的逐局结果来自先前已完成的同清单配对评测，本轮逐局核对了 256 个初态哈希。CAC-PS 从随机初始化训练，SMS 使用约 202 万步的阶段检查点，匹配评分器另用了 47,010 个采集环境步。控制了开局和通信上限，训练步数、网络结构和训练流程有差别。","",
             "## Critic 能否把伙伴评分拉开","",
             "| 检查点 | 可比较接收者决策 | 至少两人差值超过阈值 | 第一与第二名差值超过阈值 | 候选最大分差中位数 / 90% 分位 | 存在替换能改当步动作 |",
             "|---|---:|---:|---:|---:|---:|"]
    for key in ("warmup","final"):
        d=diagnostic(arms[key],margin)
        den=d["eligible"]
        span=f'{d["median"]:.5f} / {d["p90"]:.5f}' if den else "—"
        rows.append(f'| {"热身版" if key=="warmup" else "联合版"} | {den:,} | {d["any_clear"]:,} | {d["resolved"]:,} | {span} | {d["could_change"]:,} |')
        if key=="final":
            agreement=d["agreement"]
            resolved=d["resolved"]
    rows += ["",f"阈值为 {margin:.2f} 个 Critic 价值单位，Critic 的训练目标使用环境缩放回报。评测在各自策略走过的轨迹上每隔三步用目标 Critic 估值，比较至少两名合法候选。联合版的本地评分器在最优与次优差值超过阈值的 {resolved:,} 次决策里，选中 Critic 首选 {agreement:,} 次。两版访问的局面和局长可以不同。","",
             "## 用真实分支核对 Critic 的方向","",
             "| 检查点 | 实际重打的替换 | 实际得分改变 | 预测与实测均非零时的方向一致 | 预测差超过阈值时的方向一致 | 输变赢 / 赢变输 |",
             "|---|---:|---:|---:|---:|---:|"]
    probe_columns = ("step","receiver","reference","alternate","reference_action","alternate_action",
                     "predicted","actual","won_before","won_after")
    with (out/"真实换伙伴重放.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["stage","world",*probe_columns])
        for k in ("warmup","final"):
            cases=[(i,r["probe"]) for i,r in enumerate(arms[k]) if r["probe"] is not None]
            for i,p in cases:
                writer.writerow([k,i,*[p[c] for c in probe_columns]])
            n_move=sum(abs(p["actual"])>1e-6 for _,p in cases)
            nonzero=[p for _,p in cases if abs(p["actual"])>1e-6 and abs(p["predicted"])>1e-6]
            all_agree=sum(p["actual"]*p["predicted"]>0 for p in nonzero)
            relevant=[p for _,p in cases if abs(p["actual"])>1e-6 and abs(p["predicted"])>margin]
            same=sum(p["actual"]*p["predicted"]>0 for p in relevant)
            up=sum(not p["won_before"] and p["won_after"] for _,p in cases)
            down=sum(p["won_before"] and not p["won_after"] for _,p in cases)
            rows.append(f"| {'热身版' if k=='warmup' else '联合版'} | {len(cases)} | {n_move} | {all_agree}/{len(nonzero)} | {same}/{len(relevant)} | {up} / {down} |")
    rows += ["","每隔四个固定开局预选一个诊断开局。沿第一个分支已实际走过的轨迹，在确会改变接收者当步动作的备选里用固定随机流选一项，最多重打一遍。重打时校验共同前缀、同一干预帧及其余四人的动作不变。换人之后恢复该检查点自己的策略运行到终局。此表用于检验估值方向，并不按训练或部署中的自然发生率抽样。","",
             "## 运行口径","",
             f"以种子 17 从随机初始化训练。首个达到 20 万步的整批结束时，先执行仅 QMIX 和 Critic 的最后一次热身更新，再保存热身权重。实际热身 {warm_steps:,} 步，随后增加 {final_steps-warm_steps:,} 步联合学习。热身版评测以固定随机流在可见候选中选择第二伙伴，联合版以评分器贪心选人。两版动作均在合法动作中贪心执行。","",
             "[逐局配对](256局配对结果.csv) · [单次换人重放](真实换伙伴重放.csv) · [完整训练日志](metrics.jsonl) · [配置](config.json) · [评测入口](../../evaluate_cac_ps.py) · [校正后 SMS 来源](../matched_seed17/同预算校正结果.md)"]
    (out/"20万步热身与SMS配对结果.md").write_text("\n".join(rows)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
