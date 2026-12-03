"""Run the preregistered critic gate and same-checkpoint random/learned comparisons."""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from evaluate_cac_ps import from_start, read, run_game, stage_models
from matched_compare import WORLD_HASH, write


def worker(cfg):
    sys.path.insert(0,str(cfg.sms.resolve()/"src"))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["cac-ps-gate"])
    torch.set_num_threads(1)
    args,actor,critic=stage_models(cfg.run,"final",cfg.weights)
    worlds=read(cfg.manifest)["scenarios"]
    indices=read(cfg.out/"probe_indices.json") if cfg.mode=="probe" else range(len(worlds))
    for i in list(indices)[cfg.shard::cfg.workers]:
        seed=worlds[i]
        dest=cfg.out/f"{cfg.mode}_{i:03}.json"
        if dest.exists():
            continue
        reference=read(cfg.out/f"scan_{i:03}.json") if cfg.mode=="probe" else None
        if reference is not None:
            intervention=reference["case"]
            other,trace,_=from_start(args,seed,lambda env:run_game(env,seed,args,actor,critic,"warmup",True,intervention))
            original=reference["trace"]
            t,k=intervention["step"],intervention["receiver"]
            assert [list(row) for row in trace[:t]]==original[:t] and trace[t][0]==original[t][0]
            assert all(a==b for j,(a,b) in enumerate(zip(trace[t][1],original[t][1])) if j!=k)
            assert trace[t][1][k]==intervention["alternate_action"] and original[t][1][k]==intervention["reference_action"]
            write(dest,dict(intervention,world=i,actual=other["score"]-reference["random"]["score"],
                            won_before=reference["random"]["won"],won_after=other["won"]))
            continue
        collect=cfg.mode=="scan"
        result,trace,case=from_start(args,seed,lambda env:run_game(env,seed,args,actor,critic,"warmup",collect))
        sms=read(cfg.baseline/f"world_{i:03}.json")["sms"]
        assert result["initial"]==sms["initial"]
        if collect:
            write(dest,dict(random=result,trace=trace,case=case,sms=sms))
        else:
            learned,_,_=from_start(args,seed,lambda env:run_game(env,seed,args,actor,critic,"final",False))
            assert learned["initial"]==result["initial"]
            write(dest,dict(random=result,learned=learned,sms=sms))


def dispatch(cfg,mode,out,run,weights):
    out.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,__file__,str(cfg.sms),str(cfg.manifest),str(cfg.baseline),str(run),str(out),
             "--workers",str(cfg.workers),"--weights",str(weights),"--mode",mode]
    def job(i):
        with (out/f"{mode}_{i}.log").open("ab") as stream:
            subprocess.run([*command,"--shard",str(i)],stdout=stream,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(cfg.workers) as pool:
        list(pool.map(job,range(cfg.workers)))


def summarize(games):
    return {k:dict(wins=sum(r[k]["won"] for r in games),n=len(games),
                   win_rate=sum(r[k]["won"] for r in games)/len(games),
                   average=float(np.mean([r[k].get("score",r[k].get("team_return")) for r in games])))
            for k in games[0] if k in ("sms","random","learned")}


def gate(cfg):
    out=cfg.out/"1m"
    dispatch(cfg,"scan",out,cfg.run,cfg.run)
    games=[read(out/f"scan_{i:03}.json") for i in range(256)]
    candidates=[i for i,r in enumerate(games) if r["case"] is not None]
    random.Random(20261128).shuffle(candidates)
    indices=candidates[:100]
    write(out/"probe_indices.json",indices)
    dispatch(cfg,"probe",out,cfg.run,cfg.run)
    rows=[read(out/f"probe_{i:03}.json") for i in indices]
    changed=[r for r in rows if abs(r["actual"])>1e-6]
    agree=sum(r["actual"]*r["predicted"]>0 for r in changed)
    gaps=[x for r in games for x in r["random"]["gaps"]]
    move=sum(r["random"]["actions_can_change"] for r in games)
    threshold=read(cfg.run/"config.json")["model"]["rank_margin"]
    accuracy=agree/len(changed) if changed else None
    passed=len(rows)==100 and accuracy is not None and accuracy>=.60
    values=dict(steps=read(cfg.run/"summary.json")["steps"],**summarize(games),
                eligible=len(gaps),gap_above_threshold=sum(v>threshold for v in gaps),threshold=threshold,
                could_change_move=move,replayed=len(rows),actual_changed=len(changed),direction_correct=agree,
                candidate_swaps=sum(r["random"]["candidate_swaps"] for r in games),
                candidate_swaps_changed=sum(r["random"]["candidate_swaps_changed"] for r in games),
                accuracy=accuracy,gate_passed=passed,
                decision="pass" if passed else "insufficient" if len(rows)!=100 or accuracy is None else "stop")
    write(out/"summary.json",values)
    with (out/"真实换伙伴.csv").open("w",encoding="utf-8-sig",newline="") as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return values


def stage2(cfg):
    run=cfg.run.parent/"cac_ps_gate_s17_1p5m"
    if not (run/"summary.json").is_file():
        cmd=[sys.executable,"run_cac_ps.py",str(cfg.sms),str(cfg.env_config),str(run),"--resume",str(cfg.run),
             "--steps","1500000","--warmup","1000000","--util-weight",".01","--comm-start",".5",
             "--comm-anneal-steps","500000","--env-seed","12717","--save-at","1250000"]
        with (cfg.out/"stage2_training.log").open("ab") as stream:
            subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
    for name,weights in (("1p25m",run/"1250000"),("1p5m",run)):
        out=cfg.out/name
        dispatch(cfg,"pair",out,run,weights)
        games=[read(out/f"pair_{i:03}.json") for i in range(256)]
        won=np.array([int(r["learned"]["won"])-int(r["random"]["won"]) for r in games])
        draws=np.random.default_rng(20261128).integers(256,size=(20000,256))
        interval=np.quantile(won[draws].mean(1),[.025,.975]).tolist()
        write(out/"summary.json",dict(steps=read(weights/"summary.json")["steps"],**summarize(games),
              learned_only=int((won>0).sum()),random_only=int((won<0).sum()),paired_win95=interval))


def report(cfg, results, complete=False):
    path=cfg.out/"中程验证报告.md"
    first = results["random"]
    base = results["sms"]
    ratio = lambda a,b: f"{a/b:.2%}" if b else "无有效样本"
    body=["# CAC-PS 种子 17 中程验证","",
          f'热身实际训练到 {results["steps"]:,} 步。同一批 256 局中，CAC-PS 随机选第二伙伴赢 {first["wins"]} 局，胜率 {first["win_rate"]:.2%}，平均得分 {first["average"]:.3f}。校正后 SMS 赢 {base["wins"]} 局，胜率 {base["win_rate"]:.2%}，平均得分 {base["average"]:.3f}。',"",
          f'- 至少两名候选的估值差超过 {results["threshold"]:.2f} 的决策为 {results["gap_above_threshold"]}/{results["eligible"]}，占 {ratio(results["gap_above_threshold"],results["eligible"])}。',
          f'- 存在至少一个替代伙伴会改变当步动作的决策为 {results["could_change_move"]}/{results["eligible"]}，占 {ratio(results["could_change_move"],results["eligible"])}。',
          f'- 逐个枚举备选伙伴时，{results["candidate_swaps_changed"]}/{results["candidate_swaps"]} 次换人改变了当步动作，占 {ratio(results["candidate_swaps_changed"],results["candidate_swaps"])}。',
          f'- 真实重放 {results["replayed"]} 次换人，其中 {results["actual_changed"]} 次改变终局得分。Critic 判断升降方向正确 {results["direction_correct"]} 次，准确率 {ratio(results["direction_correct"],results["actual_changed"])}。预测为零时按方向未猜中计。',"",
          "按控制开局和通信上限的协议逐局核对了初态哈希。SMS 来自约 202 万步的历史校正检查点。换人样本从锁定开局中能够改变动作的决策里按固定随机流抽取，每个开局最多重打一条替代分支，选择不依赖 Critic 的预测分数。",""]
    if results["decision"]=="pass":
        body.append("达到预定的 60% 门槛，进入联合训练。")
    elif results["decision"]=="insufficient":
        body.append("未得到足额的 100 个有效重放，或没有出现终局得分改变。门槛无法有效核验，第二阶段暂停。")
    else:
        body.append("方向准确率低于 60%，第二阶段按预定规则停止。")
    if results["gate_passed"] and complete:
        body += ["","## 同权重随机选人与评分选人","",
                 "| 检查点 | 随机胜场 | 评分胜场 | 随机平均得分 | 评分平均得分 | 评分独赢 / 随机独赢 |",
                 "|---|---:|---:|---:|---:|---:|"]
        for stage in ("1p25m","1p5m"):
            row=read(cfg.out/stage/"summary.json")
            r,l=row["random"],row["learned"]
            body.append(f'| {row["steps"]:,} 步 | {r["wins"]} | {l["wins"]} | {r["average"]:.3f} | {l["average"]:.3f} | {row["learned_only"]} / {row["random_only"]} |')
    body+=["","[第一阶段汇总](1m/summary.json) · [逐条重放](1m/真实换伙伴.csv)"]
    path.write_text("\n".join(body)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sms","manifest","baseline","run","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--env-config",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--mode",choices=("all","scan","probe","pair"),default="all")
    p.add_argument("--shard",type=int)
    cfg=p.parse_args()
    if hashlib.sha256(cfg.manifest.read_bytes()).hexdigest()!=WORLD_HASH:
        raise ValueError("Use the original locked 256 openings")
    if cfg.mode!="all":
        with torch.no_grad():
            worker(cfg)
        return
    values=gate(cfg)
    report(cfg,values)
    print(json.dumps(values),flush=True)
    if values["gate_passed"]:
        stage2(cfg)
    report(cfg,values,complete=True)
    write(cfg.out/"complete.json",dict(steps=values["steps"],decision=values["decision"]))


if __name__=="__main__":
    main()
