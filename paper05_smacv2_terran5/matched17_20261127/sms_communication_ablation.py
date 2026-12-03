"""Frozen corrected-SMS inference with five communication masks."""
import argparse
import csv
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from compare import FrozenPolicy
from evaluate_cac_ps import from_start, read, start
from matched_compare import WORLD_HASH, write


ARMS = ("silent","first","random_second","sms","all_visible")
ACTOR = "b0a88f046cf458302cb80828498efdd2ffbe1069917cc07cfcb6f22e15d3d1bd"


def play(policy,env,world,arm):
    initial=start(env,world)
    rng=torch.Generator().manual_seed(615000+world["index"])
    score=0.
    packets=0
    for t in range(env.get_env_info()["episode_limit"]):
        batch,first,_,_ = policy.observe(env)
        visible=policy.mac.agent.visible(batch["obs"][:,0])
        choices=visible&~first
        if arm=="silent":
            first=torch.zeros_like(first)
            second=torch.zeros_like(first)
        elif arm=="first":
            second=torch.zeros_like(first)
        elif arm=="all_visible":
            second=choices
        else:
            draw=torch.rand(choices.shape,generator=rng)
            pick=draw.masked_fill(~choices,-torch.inf).argmax(-1,keepdim=True)
            second=torch.zeros_like(first).scatter(-1,pick,True)&choices
            assert torch.equal(second.any(-1),choices.any(-1))
        used=first|second
        assert not (used&~visible).any()
        if arm=="all_visible":
            assert torch.equal(used,visible)
        else:
            assert int(used.sum(-1).max())<={"silent":0,"first":1,"random_second":2}[arm]
        act=policy.act(batch,first,second)
        packets+=int(used.sum())
        reward,done,info=env.step(act)
        score+=float(reward)
        if done:
            break
    assert done and "battle_won" in info
    return dict(initial=initial,won=bool(info["battle_won"]),team_return=score,steps=t+1,bytes=32*packets)


def summarize(out, baseline):
    baseline_info=read(baseline/"summary.json")
    assert baseline_info["checkpoint"]==ACTOR and baseline_info["scenarios"]==256
    games=[read(out/f"world_{i:03}.json") for i in range(256)]
    assert len({g["sms"]["initial"] for g in games})==256
    assert all(len({r["initial"] for r in g.values()})==1 for g in games)
    results={}
    for arm in ARMS:
        rows=[g[arm] for g in games]
        wins=sum(r["won"] for r in rows)
        total_bytes=sum(r["bytes"] for r in rows)
        result=dict(wins=wins,n=len(rows),win_rate=wins/len(rows),
                    score=float(np.mean([r["team_return"] for r in rows])),
                    bytes_per_step=total_bytes/sum(r["steps"] for r in rows))
        results[arm]=result
    assert results["silent"]["bytes_per_step"]==0
    assert results["sms"]["wins"]==baseline_info["sms"]["won"]==75
    with (out/"256局逐局结果.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["开局","初态哈希","消息配置","胜","得分","团队步","字节"])
        for i,g in enumerate(games):
            for arm in ARMS:
                r=g[arm]
                writer.writerow([i,r["initial"],arm,int(r["won"]),r["team_return"],r["steps"],r["bytes"]])
    labels={"silent":"完全静默","first":"仅固定首位","random_second":"固定首位＋随机第二位",
            "sms":"校正后 SMS 原样","all_visible":"所有可见队友"}
    lines=["# 校正后 SMS 通信含金量体检","",
           "使用同一份 2,021,316 步动作权重与原先的 256 个锁定开局。四组新增运行只改变消息掩码。原样组复用冻结校正后 SMS 的逐局日志，所有五组逐局核对初态哈希。随机第二位从合法剩余候选中均匀采样，每局采用固定随机流。有效载荷按实际进入动作网络的每条 32 字节消息计算。","",
           "| 消息配置 | 胜场 / 256 | 胜率 | 每局平均得分 | 字节/团队步 |","|---|---:|---:|---:|---:|"]
    for arm,a in results.items():
        lines.append(f'| {labels[arm]} | {a["wins"]} | {a["win_rate"]:.2%} | {a["score"]:.3f} | {a["bytes_per_step"]:.2f} |')
    lines+=["","75 胜对应标签校正后版本的 183.09 B/团队步。185.68 B/团队步来自早期 70 胜的 SMS 版本。",
            "全通信接收所有可见队友，可能超过此权重训练时通常使用的两条消息。结论反映当前冻结权重在不同消息输入下的表现。",
            "","[逐局结果](256局逐局结果.csv) · [机器可读汇总](summary.json) · [评测代码](../../sms_communication_ablation.py)"]
    (out/"SMS通信含金量体检.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    write(out/"summary.json",results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("sms","run","manifest","baseline","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=20)
    p.add_argument("--shard",type=int)
    a=p.parse_args()
    assert hashlib.sha256(a.manifest.read_bytes()).hexdigest()==WORLD_HASH
    assert read(a.baseline/"summary.json")["checkpoint"]==ACTOR
    a.out.mkdir(parents=True,exist_ok=True)
    if a.shard is None:
        def job(i):
            with (a.out/f"shard_{i}.log").open("ab") as stream:
                subprocess.run([sys.executable,__file__,*sys.argv[1:],"--shard",str(i)],
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(job,range(a.workers)))
        summarize(a.out,a.baseline)
        return
    sys.path.insert(0,str(a.sms.resolve()/"src"))
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["sms-communication-ablation"])
    torch.set_num_threads(1)
    policy=FrozenPolicy(a.run)
    assert policy.digest==ACTOR
    with torch.no_grad():
        for world in read(a.manifest)["scenarios"][a.shard::a.workers]:
            i=world["index"]
            dest=a.out/f"world_{i:03}.json"
            if dest.exists():
                continue
            sms=read(a.baseline/f"world_{i:03}.json")["sms"]
            result={"sms":sms}
            for arm in ARMS:
                if arm!="sms":
                    result[arm]=from_start(policy.args,world,lambda env:play(policy,env,world,arm))
                    assert result[arm]["initial"]==sms["initial"],(i,arm)
            write(dest,result)


if __name__=="__main__":
    main()
