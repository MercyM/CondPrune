"""Exercise the selector data-packing statements from the installed SMS learner."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import torch as th


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("learner",type=Path)
    args=parser.parse_args()
    tree=ast.parse(args.learner.read_text(encoding="utf8"))
    fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="train")
    block=next(n for n in ast.walk(fn) if isinstance(n,ast.If)
               and any(isinstance(a,ast.Attribute) and a.attr=="enable_msg_selector"
                       for a in ast.walk(n.test))
               and any(isinstance(a,ast.Name) and a.id=="off" for a in ast.walk(n.test)))
    packing=[n for n in block.body if isinstance(n,ast.Assign)
             and isinstance(n.value,(ast.Call,ast.BinOp)) and n.targets[0].id in ("inputs","smvs","k","labels")]
    assert len(packing)==4
    code=compile(ast.Module(body=packing,type_ignores=[]),str(args.learner),"exec")
    results=[]
    for bs,ts in [(1,4),(3,1),(2,3),(3,2)]:
        n=5
        idx=th.arange(bs*ts*n).reshape(bs,ts,n)
        smv=idx.unsqueeze(-1)*n+th.arange(n)+1
        k=(1+idx).float()
        expected=(smv*k.unsqueeze(-1)).reshape(-1,n)
        ctx=dict(inputs=list(idx.unsqueeze(-1).unbind(1)),smvs=list(smv.unbind(1)),
            batch={"state":th.zeros(bs,ts+1,2)},th=th,
            self=SimpleNamespace(n_agents=n,mixer=SimpleNamespace(k=lambda state:k)))
        exec(code,ctx)
        assert th.equal(ctx["inputs"].flatten(),idx.flatten())
        assert th.equal(ctx["labels"],expected)
        # Old inputs and SMVs both used time-major; true match to their own k
        # can be tested without comparing two differently permuted row arrays.
        time_smv=smv.transpose(0,1).reshape(-1,n)
        time_k=k.transpose(0,1).reshape(-1,1)
        bad=(time_smv*k.reshape(-1,1)!=time_smv*time_k).any(1).sum().item()
        assert (bad>0)==(bs>1 and ts>1)
        results.append(dict(batch=bs,time=ts,receivers=n,rows=bs*ts*n,
                          misweighted_old=bad,misweighted_fixed=0))
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()

