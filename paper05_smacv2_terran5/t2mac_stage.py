"""Train the independent T2MAC budget adapter, then replay the registered 256 starts."""
import argparse
import copy
import gzip
import hashlib
import json
import random
import runpy
import sys
import types
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
TEST_SHA = "5fb3844d651b3678958b11dc054d1039de099ce27d15cb0cebd0ef71835c9b85"
STAGE = 2_004_643


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(cli):
    src = cli.official.resolve() / "src"
    sys.path.insert(0, str(src))
    import modules.agents
    # terran.make_env is shared with SMS; only its unused SMS subclass needs this import.
    modules.agents.__path__.append(str(cli.sms.resolve() / "src/modules/agents"))
    from terran import make_env
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["t2mac"])
    env_module = types.ModuleType("envs")
    env_module.REGISTRY = {"terran5": make_env}
    sys.modules["envs"] = env_module
    from t2mac_budget import BudgetMAC
    import controllers
    controllers.REGISTRY["t2mac_budget"] = BudgetMAC
    cfg = yaml.safe_load((src / "config/default.yaml").read_text())
    cfg.update(yaml.safe_load((src / "config/algs/tmac_p2p_comm.yaml").read_text()))
    base = json.loads((HERE / "results/seed17/config.json").read_text())
    for key in ("env_args", "ally_start", "ally_width", "obs_agent_id", "obs_last_action", "seed",
                "batch_size_run", "test_interval", "test_nepisode"):
        cfg[key] = base[key]
    cfg.update(env="terran5", runner="parallel", mac="t2mac_budget", unique_token="t2mac17",
               use_cuda=False, device="cpu", use_tensorboard=False, save_model=True,
               save_model_interval=200_000, local_results_path=str(cli.out.resolve()), t_max=STAGE)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    return src, types.SimpleNamespace(**cfg)


def check_protocol(mac):
    from t2mac_budget import packet, unpack
    with torch.no_grad():
        h = torch.linspace(-1, 1, 320).reshape(1, 5, 64)
        encoded = packet(h)
        assert encoded.shape == (1, 5, 32) and encoded.dtype == torch.uint8
        assert (unpack(encoded)-h).abs().max().item() <= 1/15 + 1e-6
        mask = torch.zeros(1, 5, 5, dtype=torch.bool)
        mask[0, 0, 1:3] = True
        q = mac.aggregate_received(h, mask)[0]
        changed = h.clone()
        changed[:, 3:] = -changed[:, 3:]
        assert torch.equal(q[:, 0], mac.aggregate_received(changed, mask)[0][:, 0])
        # Validate the vectorized evidence rule against the author's pairwise fusion.
        e = torch.arange(1, 1+2*mac.args.n_actions).float().reshape(2, -1)
        strength = (e+1).sum(-1, keepdim=True)
        b, u = e / strength, mac.args.n_actions / strength
        belief, uncertainty = mac.agent.combine(b[:1], u[:1], b[1:], u[1:])
        expected = e.sum(0) + e.prod(0)/mac.args.n_actions
        assert torch.allclose(mac.agent.belief_to_evidence(belief, uncertainty)[0], expected, rtol=1e-5)


def train(cli, src, args):
    import runners
    from runners.parallel_runner import ParallelRunner
    from utils.logging import Logger, get_logger

    class StageRunner(ParallelRunner):
        def setup(self, scheme, groups, preprocess, mac):
            super().setup(scheme, groups, preprocess, mac)
            check_protocol(mac)
            save(cli.out / "config.json", vars(args))

        @torch.no_grad()
        def run(self, test_mode=False):
            batch = super().run(test_mode)
            if not test_mode:
                save(cli.out / "progress.json", {"train_steps": self.t_env})
            return batch

        def close_env(self):
            super().close_env()
            assert self.t_env > STAGE
            final = cli.out / "stage_actor"
            final.mkdir(exist_ok=True)
            self.mac.save_models(final)
            save(final / "stage.json", dict(steps=self.t_env, sha256=digest(final / "agent.th")))

    runners.REGISTRY["parallel"] = StageRunner
    runpy.run_path(str(src / "run.py"))["run_sequential"](args, Logger(get_logger()))


@torch.no_grad()
def evaluate(cli, args):
    from terran import StepBatch, make_env
    from t2mac_budget import BudgetMAC
    manifest = HERE / "test_scenarios.json"
    assert digest(manifest) == TEST_SHA
    worlds = json.loads(manifest.read_bytes())["scenarios"]
    ref = HERE / "results/stage_seed17_2m/compare17/paired.jsonl.gz"
    stage = cli.out / "stage_actor"
    meta = json.loads((stage / "stage.json").read_bytes())
    assert meta["steps"] > STAGE and digest(stage / "agent.th") == meta["sha256"]
    args = types.SimpleNamespace(**json.loads((cli.out / "config.json").read_bytes()))
    window = make_env(**args.env_args)
    try:
        obs_size = window.get_env_info()["obs_shape"]
    finally:
        window.close()
    mac = BudgetMAC({"obs": {"vshape": obs_size}}, {}, args)
    mac.load_models(stage)
    mac.agent.eval()
    rows = []
    paired = cli.out / "episodes.jsonl"
    if paired.exists():
        rows = [json.loads(line) for line in paired.read_bytes().splitlines()]
    with gzip.open(ref, "rt") as original, paired.open("a", encoding="utf8") as output:
        for i, world in enumerate(worlds):
            sms, p05 = [json.loads(next(original)) for _ in range(2)]
            assert i == world["index"] == sms["index"] == p05["index"]
            assert sms["arm"] == "sms" and p05["arm"] == "p05"
            assert sms["initial_hash"] == p05["initial_hash"]
            if i < len(rows):
                assert rows[i]["index"] == i and rows[i]["initial_hash"] == sms["initial_hash"] and rows[i]["actor"] == meta["sha256"]
                continue
            assert world["sc2_seed"] % 1000 == 0
            env = make_env(**dict(args.env_args, seed=world["sc2_seed"]//1000))
            try:
                reset = copy.deepcopy(world["reset_config"])
                for key in ("ally_start_positions", "enemy_start_positions"):
                    reset[key]["item"] = np.asarray(reset[key]["item"])
                env.env.reset(reset)
                state_hash = hashlib.sha256(np.asarray(env.get_state(), dtype="<f4").tobytes()).hexdigest()
                assert state_hash == sms["initial_hash"]
                mac.init_hidden(1)
                total, messages = 0.0, 0
                for t in range(env.env.episode_limit):
                    obs = torch.from_numpy(np.asarray(env.get_obs(), dtype=np.float32))[None,None]
                    avail = torch.tensor(np.asarray(env.get_avail_actions()))[None,None]
                    batch = StepBatch(obs=obs, avail_actions=avail)
                    actions = mac.select_actions(batch, 0, meta["steps"], test_mode=True)[0]
                    mask = mac.last_routes[0]
                    counts = mask.sum(-1)
                    visible = obs[0,0,:,args.ally_start:args.ally_start+4*args.ally_width:args.ally_width] > 0
                    ids = torch.arange(5)
                    candidates = ids.expand(5,5)[~torch.eye(5,dtype=torch.bool)].reshape(5,4)
                    allowed = torch.zeros_like(mask).scatter_(-1, candidates, visible)
                    order = ((ids[None,:]-ids[:,None]) % 5).masked_fill(~allowed,5)
                    first = order.argmin(-1)
                    assert torch.equal(counts, visible.sum(-1).clamp_max(2))
                    assert not (mask & ~allowed).any() and mask[ids,first][allowed.any(-1)].all()
                    assert avail[0,0,ids,actions].all()
                    messages += int(counts.sum())
                    reward, done, info = env.step(actions.tolist())
                    total += float(reward)
                    if done:
                        break
                assert done
                row = dict(index=i, initial_hash=state_hash, actor=meta["sha256"], t2mac_won=bool(info.get("battle_won",False)),
                           t2mac_return=total, steps=t+1, bytes=32*messages, sms_won=sms["won"], sms_return=sms["team_return"],
                           p05_won=p05["won"], p05_return=p05["team_return"])
                output.write(json.dumps(row)+"\n")
                output.flush()
                rows.append(row)
            finally:
                env.close()
    assert len(rows) == len(worlds) == 256
    results = {arm: dict(wins=sum(r[arm+"_won"] for r in rows), mean_return=mean(r[arm+"_return"] for r in rows))
               for arm in ("t2mac","sms","p05")}
    snapshots = cli.out / "models/t2mac17"
    earliest = min((p for p in snapshots.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    initial = torch.load(earliest / "agent.th", map_location="cpu")
    changes = {name: (param-initial[name]).abs().max().item() for name,param in mac.agent.state_dict().items()
               if name.startswith(("fc_msg_1.", "fc_msg_2."))}
    assert len(changes) == 4
    save(cli.out / "comparison.json", dict(n=len(rows), stage=meta, methods=results, mean_t2mac_bytes=mean(r["bytes"] for r in rows),
                                          gate_reference_step=int(earliest.name), gate_max_changes=changes))
    lines = ["# 种子 17 同预算独立基线阶段结果", "",
             f"T2MAC 同预算适配版训练至 {meta['steps']:,} 步。三种方法的 256 个初始状态哈希逐局一致。",
             "", "| 方法 | 胜场 / 256 | 胜率 | 平均团队回报 |", "| --- | ---: | ---: | ---: |"]
    for arm,title in (("t2mac","T2MAC 同预算适配版"),("p05","05"),("sms","SMS")):
        m = results[arm]
        lines.append(f"| {title} | {m['wins']} | {100*m['wins']/256:.2f}% | {m['mean_return']:.3f} |")
    diff = results["p05"]["wins"] - results["t2mac"]["wins"]
    reward_diff = results["p05"]["mean_return"] - results["t2mac"]["mean_return"]
    lines.extend(["", f"05 相对 T2MAC 的胜场差为 {diff:+d}，平均团队回报差为 {reward_diff:+.3f}。这是一个种子的阶段结果。"])
    for arm, title in (("t2mac", "T2MAC 同预算适配版"), ("sms", "SMS")):
        wins = results["p05"]["wins"] - results[arm]["wins"]
        rewards = results["p05"]["mean_return"] - results[arm]["mean_return"]
        win_text = "更高" if wins > 0 else "更低" if wins < 0 else "持平"
        reward_text = "更高" if rewards > 0 else "更低" if rewards < 0 else "持平"
        lines.append(f"在这 256 局中，相对 {title}，05 的胜率{win_text}，平均团队回报{reward_text}。")
    lines.append(f"T2MAC 平均每局传送 {mean(r['bytes'] for r in rows):.1f} 字节消息。"
                 f"从第 {earliest.name} 步到本次检查点，伙伴评分头各参数的最大绝对改变量为 {max(changes.values()):.8g}。")
    lines.extend(["", "此前在同一段观测上重放，第 447 步和第 600,912 步的模型在 105 次可换人决策中有 19 次选了不同的伙伴，"
                  "该段数据的 900 个监督标签全为零。因此即使两种方法的胜率有差距，也不能据此把差距归因于伙伴评分的好坏。"
                  "[权重核对和解释](独立基线运行记录.md)"])
    dest = cli.out / "三方阶段结果.md"
    temp = dest.with_suffix(".tmp")
    temp.write_text("\n".join(lines)+"\n", encoding="utf8")
    temp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train","evaluate"])
    p.add_argument("official", type=Path)
    p.add_argument("sms", type=Path)
    p.add_argument("out", type=Path)
    cli = p.parse_args()
    cli.out.mkdir(parents=True, exist_ok=True)
    src, args = setup(cli)
    if cli.mode == "train":
        train(cli, src, args)
    else:
        evaluate(cli, args)
