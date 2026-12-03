# CondPrune experiment code

This snapshot contains the project code for *Conditional Partner Selection and Variable-Degree Pruning Under Limited Communication*. It was copied from the experiment server on 2 December 2026. The locked SMACv2 scenario JSON is an input fixture. The archive contains source and launch scripts, without trained models, episode records, result tables, or game binaries.

## Entry points

| Task | Source |
| --- | --- |
| Predator–Prey and the QMIX CondPrune implementation | [Training](paper05_smacv2_terran5/communication_need_20261128/seed17_completion/train.py), [routing](paper05_smacv2_terran5/communication_need_20261128/seed17_completion/pp_routing.py), [evaluation](paper05_smacv2_terran5/communication_need_20261128/seed17_completion/evaluate_prune_pp.py) |
| Listener–Speaker with DOP | [Sparse routing and training](paper05_smacv2_terran5/communication_need_20261128/seed17_completion/native_listener_sparse.py), [baselines](paper05_smacv2_terran5/communication_need_20261128/seed17_completion/native_listener_dop.py) |
| Independent starts and matched-state interventions | [Audit scripts](paper05_smacv2_terran5/communication_need_20261128/seed17_completion/revision_audit_20261202/) |
| Hallway and SMACv2 diagnostics | [Hallway](paper05_hallway_e013279_20261124a/), [SMACv2](paper05_smacv2_terran5/), [matched comparison](paper05_smacv2_terran5/matched17_20261127/) |

The Python entry points provide argument descriptions through `--help` once their dependencies are installed. Several original Linux launchers contain server-specific paths. Set those paths to the local Python interpreter, upstream checkout, and output location before running them. The revision audit imports shared modules from its parent directory, so include that directory on `PYTHONPATH` when launching audit scripts. Evaluation requires checkpoints produced by training with the corresponding configuration.

## Upstream dependencies

- [SMS author repository](https://github.com/DiXue98/SMS) for the original communication baseline and Listener–Speaker environment. The audit launcher applies the label-layout correction to its working copy.
- [SMACv2](https://github.com/oxwhirl/smacv2) and a compatible StarCraft II installation for the SMACv2 diagnostics.
- [T2MAC author repository](https://github.com/ZangZehua/T2MAC) for the budget-adapted T2MAC comparison.

The upstream projects remain separate dependencies. Follow their respective licensing terms.

