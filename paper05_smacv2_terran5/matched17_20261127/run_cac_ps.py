"""Train CAC-PS using the archived SMS parallel runner, replay buffer and QMIX mixer."""
import argparse
from collections import deque
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from cac_ps import CACAgent, CACLearner, JointCritic, masked_logits
from matched_compare import write


class CACController:
    def __init__(self, agent, args):
        self.agent,self.args = agent,args
        self.action_selector = SimpleNamespace(epsilon=1.)

    def init_hidden(self, batch_size):
        self.history = next(self.agent.parameters()).new_zeros(batch_size,self.agent.n,64)

    def select_actions(self, batch, t_ep, t_env, bs, test_mode=False):
        device = self.history.device
        obs = batch["obs"][:,t_ep].to(device)
        legal = batch["avail_actions"][:,t_ep].to(device).bool()
        h = self.agent.hidden(obs,self.history)
        self.history = h
        packets,first,candidates,features = self.agent.context(obs,legal,h)
        elapsed = t_env + int(batch["filled"][:,1:t_ep+1].sum())
        frac = min(1.,elapsed/self.args.anneal_steps)
        comm_frac = min(1.,max(0.,(elapsed-self.args.warmup)/self.args.comm_anneal_steps))
        comm_rate = 1. if self.args.pure_warmup or elapsed<self.args.warmup else self.args.comm_start+(.05-self.args.comm_start)*comm_frac
        communication = 0. if test_mode else comm_rate
        explore = 0. if test_mode else 1.-.95*frac
        self.action_selector.epsilon = explore
        mode = self.args.route_mode
        noise = None
        if mode=="dynamic":
            scores = self.agent.scorer(features).squeeze(-1)
            noise = torch.zeros_like(scores) if test_mode else torch.rand_like(scores).clamp_(1e-6,1-1e-6).logit()
            second = (scores+noise>=0)&candidates
        else:
            second = self.agent.route(candidates,features,1. if mode=="fixed-random" else communication)
        route = first | second
        q = self.agent.q(h,packets*route.unsqueeze(-1))
        greedy = masked_logits(q,legal).argmax(-1)
        if explore:
            random_action = masked_logits(torch.rand_like(q),legal).argmax(-1)
            greedy = torch.where(torch.rand_like(q[...,0])<explore,random_action,greedy)
        record = {"route":route[bs].cpu()}
        if mode!="cac":
            record["has_candidates"] = candidates[bs].any(-1,keepdim=True).cpu()
            if noise is not None:
                record["gate_noise"] = noise[bs].cpu()
        if test_mode:
            remaining = candidates[bs] & ~second[bs]
            alternate_index = remaining.long().argmax(-1,keepdim=True)
            alternate = torch.zeros_like(remaining).scatter(-1,alternate_index,True) & remaining
            can_compare = remaining.any(-1)
            q_alt = self.agent.q(h[bs],packets[bs]*(first[bs]|alternate).unsqueeze(-1))
            act_alt = masked_logits(q_alt,legal[bs]).argmax(-1)
            record["probe"] = torch.stack((can_compare,can_compare & (act_alt!=greedy[bs])),dim=-1).cpu()
        batch.update(record,bs=bs,ts=t_ep,mark_filled=False)
        return greedy[bs].cpu()


def evaluate(runner):
    start = runner.t_env
    with torch.no_grad():
        batch = runner.run(test_mode=True)
    # ParallelRunner can flush its own application logger. Its final environment
    # counters are cumulative, so query the per-run aggregate logged by it.
    assert runner.t_env==start
    valid = batch["filled"][:,:-1].bool() & batch["filled"][:,1:].bool()
    scores = (batch["reward"][:,:-1]*valid).sum(dim=1).flatten().tolist()
    payload = (batch["route"][:,:-1]&valid.unsqueeze(-1)).sum()
    probes = (batch["probe"][:,:-1]&valid.unsqueeze(-1)).sum(dim=(0,1,2))
    metrics = dict(games=batch.batch_size,score=float(np.mean(scores)),
                   payload_bytes=32*int(payload),decision_frames=int(valid.sum()),
                   eligible=int(probes[0]),changed_action=int(probes[1]),
                   won=int(round(runner.logger.stats["test_battle_won_mean"][-1][1]*batch.batch_size)))
    return metrics


def save_checkpoint(out, learner, steps, updates, seed, replay=None):
    """Keep the full pre-selection policy distinct from the joint-training policy."""
    out.mkdir(parents=True,exist_ok=True)
    checkpoint = out/"checkpoint.th"
    temporary = checkpoint.with_suffix(".tmp")
    data = dict(agent=learner.agent.state_dict(),mixer=learner.mixer.state_dict(),
                targets=[m.state_dict() for m in learner.targets],optimizer=learner.opt.state_dict(),
                steps=steps,updates=updates)
    if hasattr(learner,"critic"):
        data["critic"]=learner.critic.state_dict()
    torch.save(data,temporary)
    temporary.replace(checkpoint)
    if replay is not None:
        temp = out/"replay.tmp"
        torch.save(dict(data=replay.data.transition_data,index=replay.buffer_index,count=replay.episodes_in_buffer),temp)
        temp.replace(out/"replay.th")
    write(out/"summary.json",dict(steps=steps,updates=updates,seed=seed,
                                  sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sms",type=Path,help="Checkout containing the pinned SMS src directory")
    parser.add_argument("env_config",type=Path,help="Existing 05 SMACv2 config.json")
    parser.add_argument("out",type=Path,help="New output directory")
    parser.add_argument("--steps",type=int,default=5000000)
    parser.add_argument("--warmup",type=int,default=200000)
    parser.add_argument("--anneal-steps",type=int,default=500000)
    parser.add_argument("--eval-interval",type=int,default=50000)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--buffer",type=int,default=512)
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--util-weight",type=float,default=.05)
    parser.add_argument("--resume",type=Path,help="Checkpoint directory to resume (optimizer and all targets are restored)")
    parser.add_argument("--env-seed",type=int)
    parser.add_argument("--pure-warmup",action="store_true")
    parser.add_argument("--comm-start",type=float,default=1.)
    parser.add_argument("--comm-anneal-steps",type=int,default=500000)
    parser.add_argument("--save-at",type=int,action="append",default=[])
    parser.add_argument("--save-replay",action="store_true")
    parser.add_argument("--route-mode",choices=["cac","dynamic","fixed-random"],default="cac")
    args=parser.parse_args()
    if min(args.steps,args.workers,args.batch,args.buffer,args.eval_interval,args.anneal_steps,args.comm_anneal_steps)<=0:
        parser.error("Steps, workers, batch, buffer, annealing and evaluation interval must be positive")
    if args.buffer<max(args.batch,args.workers) or args.warmup<0 or args.util_weight<0:
        parser.error("Replay capacity must cover the worker and sample batches; warmup and weights must be non-negative")
    if not .05<=args.comm_start<=1:
        parser.error("--comm-start must be in [0.05, 1]")
    return args


def main():
    config = cli()
    sys.path.insert(0,str(config.sms.resolve()/"src"))
    from absl import flags
    from components.episode_buffer import ReplayBuffer
    from envs import REGISTRY
    from modules.mixers.qmix import QMixer
    from runners.parallel_runner import ParallelRunner
    from terran import make_env, observation_layout
    from utils.logging import Logger, get_logger
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["CAC-PS"])
    if config.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch installation")
    torch.set_num_threads(1)
    base = json.loads(config.env_config.read_text())
    env_args = dict(base["env_args"],seed=config.seed if config.env_seed is None else config.env_seed)
    probe = make_env(**env_args)
    try:
        env_info = probe.get_env_info()
        ally_start,ally_width = observation_layout(probe)
    finally:
        probe.close()
    if (env_info["n_agents"],env_info["n_actions"],env_info["obs_shape"],ally_width)!=(5,11,82,8):
        raise ValueError(f"Expected pinned Terran 5v5 observation and action layout; received {env_info}")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    opts = dict(env="cac_terran5",mac="cac_ps",n_agents=5,n_actions=11,msg_dim=8,
                state_shape=env_info["state_shape"],ally_start=ally_start,ally_width=ally_width,
                batch_size_run=config.workers,test_nepisode=config.workers,runner_log_interval=5000,
                device="cpu",env_args=env_args,pre_transition_items=["state","avail_actions","obs"],
                post_transition_items=["reward","terminated"],mixing_embed_dim=32,gamma=.99,
                trace=.6,lr=.001,warmup=config.warmup,anneal_steps=config.anneal_steps,
                temperature=.5,critic_temperature=.5,rank_margin=.01,rank_weight=1.,
                critic_weight=1.,selector_weight=.5,util_weight=config.util_weight,target_rate=.005,
                pure_warmup=config.pure_warmup,comm_start=config.comm_start,comm_anneal_steps=config.comm_anneal_steps,
                route_mode=config.route_mode)
    args = SimpleNamespace(**opts)
    config.out.mkdir(parents=True,exist_ok=False)
    out = config.out
    write(out/"config.json",dict(model=opts,run={k:str(v) if isinstance(v,Path) else v for k,v in vars(config).items()}))
    REGISTRY[args.env] = make_env
    logger = Logger(get_logger())
    class TrackedRunner(ParallelRunner):
        pending_train = None

        def _log(self, returns, stats, prefix):
            if not prefix:
                n = int(stats["n_episodes"])
                self.pending_train = dict(kind="training_rollouts",steps=self.t_env,
                                          games=n,won=int(stats.get("battle_won",0)),
                                          win_rate=float(stats.get("battle_won",0)/n),
                                          score=float(np.mean(returns)),
                                          epsilon=float(self.mac.action_selector.epsilon))
            super()._log(returns,stats,prefix)

    training = TrackedRunner(args,logger)
    # Use a separate development runner so evaluation doesn't consume training seeds/episodes.
    development = None
    try:
        dev_args = SimpleNamespace(**{**opts,"env_args":dict(env_args,seed=config.seed+10000)})
        development = ParallelRunner(dev_args,Logger(get_logger()))
        n,obs_width = args.n_agents,env_info["obs_shape"]
        scheme = {"state":{"vshape":args.state_shape},"obs":{"vshape":obs_width,"group":"agents"},
                  "avail_actions":{"vshape":args.n_actions,"group":"agents","dtype":torch.bool},
                  "actions":{"vshape":1,"group":"agents","dtype":torch.long},
                  "route":{"vshape":n,"group":"agents","dtype":torch.bool},
                  "probe":{"vshape":2,"group":"agents","dtype":torch.bool},
                  "reward":{"vshape":1},"terminated":{"vshape":1,"dtype":torch.bool}}
        groups = {"agents":n}
        if config.route_mode!="cac":
            scheme["gate_noise"]={"vshape":n,"group":"agents"}
            scheme["has_candidates"]={"vshape":1,"group":"agents","dtype":torch.bool}
        buffer = ReplayBuffer(scheme,groups,config.buffer,env_info["episode_limit"]+1,device="cpu")
        agent = CACAgent(args,obs_width).to(config.device)
        mixer = QMixer(args).to(config.device)
        if config.route_mode=="cac":
            critic = JointCritic(args,obs_width).to(config.device)
            learner = CACLearner(agent,mixer,critic,args)
        else:
            from budget_qmix import BudgetLearner
            learner = BudgetLearner(agent,mixer,args)
        controllers = [CACController(agent,args) for _ in range(2)]
        for runner,controller in zip((training,development),controllers):
            runner.setup(scheme,groups,{},controller)
        num_updates = 0
        if config.resume:
            resume = config.resume
            meta = json.loads((resume/"summary.json").read_text())
            checkpoint = resume/"checkpoint.th"
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=meta["sha256"]:
                raise ValueError("Resume checkpoint digest mismatch")
            saved = torch.load(checkpoint,map_location=config.device)
            if saved["steps"]!=meta["steps"] or meta["seed"]!=config.seed or not saved["steps"]<config.steps:
                raise ValueError("Incompatible resume checkpoint")
            models = [(agent,"agent"),(mixer,"mixer")]
            if config.route_mode=="cac":
                models.append((critic,"critic"))
            for model,key in models:
                model.load_state_dict(saved[key])
            for model,weights in zip(learner.targets,saved["targets"]):
                model.load_state_dict(weights)
            if config.route_mode=="cac" or "critic" not in saved:
                learner.opt.load_state_dict(saved["optimizer"])
                restored_optimizer = True
            else:
                # Gate and fixed control share initial parameters; Adam is
                # reset because the old groups also contained the retired Critic.
                with torch.no_grad():
                    agent.scorer[-1].weight.zero_()
                    agent.scorer[-1].bias.fill_(-.7)
                learner.targets[0].scorer.load_state_dict(agent.scorer.state_dict())
                restored_optimizer = False
            training.t_env,num_updates = saved["steps"],saved["updates"]
            if (resume/"replay.th").exists():
                past = torch.load(resume/"replay.th",map_location="cpu")
                for key,value in buffer.data.transition_data.items():
                    if key in past["data"]:
                        value.copy_(past["data"][key])
                buffer.buffer_index,buffer.episodes_in_buffer = past["index"],past["count"]
            write(out/"resume.json",dict(steps=training.t_env,updates=num_updates,
                                         parent_sha256=meta["sha256"],adam_restored=restored_optimizer,
                                         replay_episodes=buffer.episodes_in_buffer))
        next_eval = training.t_env+config.eval_interval
        recent = deque(maxlen=10)
        with (out/"metrics.jsonl").open("w",encoding="utf8") as log:
            def append(record):
                log.write(json.dumps(record)+"\n")
                log.flush()
            while training.t_env<config.steps:
                before = training.t_env
                with torch.no_grad():
                    played = training.run()
                    buffer.insert_episode_batch(played)
                    if training.pending_train:
                        append(training.pending_train)
                        training.pending_train=None
                    if config.route_mode!="cac":
                        real=played["filled"][:,:-1].bool() & played["filled"][:,1:].bool()
                        candidate=played["has_candidates"][:,:-1].squeeze(-1) & real
                        extra=(played["route"][:,:-1].sum(-1)-1).clamp_min(0)
                        recent.append((int((extra*candidate).sum()),int(candidate.sum())))
                        used=sum(a for a,b in recent)/max(1,sum(b for a,b in recent))
                        if config.route_mode=="dynamic" and len(recent)==10 and used>1.1:
                            learner.budget_weight=2.
                if buffer.can_sample(config.batch):
                    batch = buffer.sample(config.batch)
                    batch = batch[:,:int(batch.max_t_filled())]
                    batch.to(config.device)
                    losses = learner.update(batch,-1 if config.pure_warmup else before)
                    if config.route_mode!="cac":
                        losses["rollout_extra"]=used
                    num_updates += 1
                    append(dict(kind="update",steps=training.t_env,phase="warmup" if before<config.warmup else "joint",**losses))
                if not config.pure_warmup and before<config.warmup<=training.t_env:
                    save_checkpoint(out/"warmup",learner,training.t_env,num_updates,config.seed)
                    print(json.dumps(dict(kind="warmup_saved",steps=training.t_env,updates=num_updates)),flush=True)
                for milestone in config.save_at:
                    if before<milestone<=training.t_env:
                        save_checkpoint(out/str(milestone),learner,training.t_env,num_updates,config.seed)
                if training.t_env>=next_eval or training.t_env>=config.steps:
                    metrics = evaluate(development)
                    append(dict(kind="development",steps=training.t_env,**metrics))
                    print(json.dumps(dict(steps=training.t_env,**metrics)),flush=True)
                    next_eval = training.t_env+config.eval_interval
        save_checkpoint(out,learner,training.t_env,num_updates,config.seed,buffer if config.save_replay else None)
    finally:
        training.close_env()
        if development is not None:
            development.close_env()


if __name__=="__main__":
    main()
