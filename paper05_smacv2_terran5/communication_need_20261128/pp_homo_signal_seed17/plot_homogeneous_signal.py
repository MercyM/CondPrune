"""Measured homogeneous Predator–Prey tracing, intervention and trade-off figures."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator


COLORS = ["#33778A", "#934B69", "#A26432", "#667D4B", "#576E9F", "#815B46"]
NAMES = {"zero":"0-Comm", "full":"FullComm", "fixed1":"Fixed-1",
         "random2":"Random-2", "sms2":"SMS-2", "condgate":"CondGate",
         "signaling_gate":"SignalingGate"}
ACTIONS = ["Stay", "North", "South", "West", "East", "Capture"]


def read(path):
    return json.loads(path.read_text())


def save(fig, out, stem):
    fig.savefig(out/f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out/f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def field(ax):
    ax.set(xlim=(-.5, 9.5), ylim=(9.5, -.5), xlabel="Column", ylabel="Row", aspect="equal")
    ax.set_xticks(range(0, 10, 2))
    ax.set_yticks(range(0, 10, 2))
    ax.set_xticks(np.arange(-.5, 10), minor=True)
    ax.set_yticks(np.arange(-.5, 10), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="#EBEBE8", lw=.55)


def partition(edges):
    adj = {i: set() for i in range(len(edges))}
    for dest, row in enumerate(edges):
        senders = [k for k in adj if k != dest]
        for origin, on in zip(senders, row):
            if on:
                adj[origin].add(dest)
                adj[dest].add(origin)
    groups = []
    remaining = set(adj)
    while remaining:
        start = min(remaining)
        group, todo = {start}, [start]
        while todo:
            new = adj[todo.pop()] - group
            group |= new
            todo.extend(sorted(new))
        groups.append(sorted(group))
        remaining -= group
    return groups


def same_frame(rows, out):
    candidates = [(i, f) for i, row in enumerate(rows) for f in row["frames"] if f["reward"] > 0]
    index, frame = max(candidates, key=lambda r: len(partition(r[1]["edges"])))
    fig = plt.figure(figsize=(7.35, 3.65), layout="constrained")
    spatial = fig.add_subplot(121)
    latent = fig.add_subplot(122, projection="3d")
    field(spatial)
    spatial.set_title("a   Grid and delivered messages", loc="left")
    pos = np.asarray(frame["predators"])[:, ::-1]
    groups = partition(frame["edges"])
    ids = {j: k for k, group in enumerate(groups) for j in group}
    for k, group in enumerate(groups):
        if len(group) <= 1:
            continue
        low, high = pos[group].min(0), pos[group].max(0)
        dims = np.minimum((high-low+1.6)*1.38, [10.,10.])
        spatial.add_patch(Ellipse((low+high)/2, *dims, facecolor="none", edgecolor=COLORS[k],
                                  linewidth=.85, linestyle="--", alpha=.75))
    for xy in frame["prey"]:
        if xy is not None:
            spatial.scatter(xy[1], xy[0], marker="*", c="#252827", s=52, zorder=6)
    for i, (x, y) in enumerate(pos):
        color = COLORS[ids[i]]
        if frame["actions"][i] == 5:
            spatial.add_patch(Rectangle((x-1.5, y-1.5), 3, 3, color=color, alpha=.1, lw=0))
        spatial.scatter(x, y, edgecolor=color, facecolor="white", s=54, zorder=7)
        spatial.annotate(f"P{i}", (x, y), xytext=(4, -7), textcoords="offset points", color=color, zorder=8)
        for j, on in zip((j for j in range(len(pos)) if j != i), frame["edges"][i]):
            if on:
                spatial.add_patch(FancyArrowPatch(pos[j], pos[i], arrowstyle="-|>", mutation_scale=8,
                                                   color=mpl.colormaps["viridis"](frame["signal"][j]),
                                                   shrinkA=6, shrinkB=6, linewidth=.6+frame["signal"][j]*1.35,
                                                   alpha=.74, connectionstyle="arc3,rad=.08"))
    legend = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,1), cmap="viridis")
    fig.colorbar(legend, ax=spatial, fraction=.038, pad=.018, label="Sender signal")
    spatial.text(.02, -.21, f"World {index} | team-step {frame['step']+1} | reward {frame['reward']:+.1f}",
                 transform=spatial.transAxes, fontsize=7)

    flat = np.asarray([q for r in rows for f in r["frames"] for q in f["q"]])
    flat -= flat.mean(-1, keepdims=True)
    mean = flat.mean(0)
    _, _, basis = np.linalg.svd(flat-mean, full_matrices=False)
    q = np.asarray(frame["q"])
    proj = (q-q.mean(-1, keepdims=True)-mean)@basis[:2].T
    legal_q = np.sort(np.where(frame["legal"], q, -np.inf), axis=-1)
    margin = legal_q[:, -1]-legal_q[:, -2]
    for i, (xy, z) in enumerate(zip(proj, margin)):
        latent.scatter(*xy, z, color=COLORS[ids[i]], s=35, depthshade=False)
        latent.text(*xy, z, f" P{i}", fontsize=8)
    latent.set(xlabel="Q PCA 1", ylabel="Q PCA 2")
    latent.set_title("b   Action space of the same six agents", loc="left")
    latent.text2D(.98, .85, "Z: top-two legal Q gap", ha="right", transform=latent.transAxes, fontsize=7)
    for axis in (latent.xaxis, latent.yaxis, latent.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    latent.view_init(23, -57)
    save(fig, out, "fig1_same_frame_3d_grouping")
    return dict(world=index, step=frame["step"], reward=frame["reward"])


def edge_swap(swaps, out):
    if not swaps:
        return []
    ranked = sorted(swaps, key=lambda x: x["high_branch"]["returns"]-x["low_branch"]["returns"])
    examples = [ranked[-1], ranked[0]]
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 5.25), layout="constrained")
    for col, case in enumerate(examples):
        prefs, track = axs[:, col]
        field(track)
        loc = case["receiver"]
        for a, branch in enumerate(("high_branch", "low_branch")):
            row = case[branch]
            label = "Saw prey / high signal" if a==0 else "No prey / low signal"
            x = np.arange(len(ACTIONS))+(a-.5)*.36
            prefs.bar(x, row["preferences"], width=.34, color=COLORS[a], label=label)
            p = np.asarray(row["trajectory"])[:, loc]
            track.plot(p[:,1], p[:,0], marker=("o","s")[a], color=COLORS[a], markersize=3.3, label=label)
            track.scatter(p[-1,1], p[-1,0], s=19, edgecolor="#313331", color=COLORS[a], zorder=5)
        prefs.set(xticks=range(len(ACTIONS)), xticklabels=ACTIONS, ylabel="Softmax(Q) for display", ylim=(0,1))
        prefs.legend(fontsize=7, loc="upper right")
        prefs.set_title(f"{chr(97+col)}   Uninformed receiver P{loc}", loc="left")
        for prey in case["prey"]:
            if prey is not None:
                track.scatter(prey[1], prey[0], marker="*", s=63, c="#252827", zorder=4)
        high, low = case["high_branch"]["returns"], case["low_branch"]["returns"]
        track.set_title(f"{chr(99+col)}   World {case['world']} | step {case['step']+1} | return difference {high-low:+.1f}",
                        loc="left", fontsize=8)
    save(fig, out, "fig2_edge_swap_reversal")
    return [{key: x[key] for key in ("world","step","receiver","high","low")} for x in examples]


def performance(root, results, out):
    fig, (a, b) = plt.subplots(1,2,figsize=(7.3,3.45),layout="constrained")
    logs = [json.loads(s) for s in (root/"signaling_gate.log").read_text().splitlines() if s.startswith("{")]
    a.plot([v["steps"]/1e5 for v in logs], [v["score"] for v in logs], color=COLORS[0], label="Training return")
    a.axvline(1., ls=":", lw=.75, color="#777777")
    traffic = a.twinx()
    one = root/"signaling_gate/budget_at_200k.json"
    if one.exists():
        traffic.scatter(2., read(one)["training_rollout_bytes"], color=COLORS[1], label="Training traffic at 200k", s=26)
    new = results["arms"]["signaling_gate"]
    traffic.scatter(3., new["bytes_per_team_step"], s=32, marker="D", color=COLORS[1], label="Locked-test traffic")
    a.set(xlabel="Adaptation steps (×100,000)", ylabel="Training return per episode")
    traffic.set_ylabel("Bytes per team-step", color=COLORS[1])
    aa, al = a.get_legend_handles_labels()
    bb, bl = traffic.get_legend_handles_labels()
    a.legend(aa+bb, al+bl, loc="upper left", fontsize=7)
    a.set_title("a   Adaptation and recorded traffic", loc="left")
    pts = [(v["bytes_per_team_step"],v["mean_return"]) for v in results["arms"].values()]
    pareto = sorted(p for p in pts if not any(q[0]<=p[0] and q[1]>=p[1] and q!=p for q in pts))
    b.step(*zip(*pareto), where="post", linestyle="--", color="#828482", linewidth=.65)
    offsets = {"zero":(4,4),"full":(-4,4),"fixed1":(-4,4),"random2":(6,5),"sms2":(6,-10),
               "condgate":(-4,4),"signaling_gate":(-5,9)}
    for (method, _), (x,y) in zip(results["arms"].items(), pts):
        is_ours = method=="signaling_gate"
        b.scatter(x,y,marker="*" if is_ours else "o", s=72 if is_ours else 29,
                  color=COLORS[1] if is_ours else "#526A71", zorder=3)
        dx,dy = offsets[method]
        b.annotate(NAMES[method],(x,y),textcoords="offset points",xytext=(dx,dy),ha="right" if dx<0 else "left",fontsize=7)
    b.margins(x=.13,y=.20)
    b.set(xlabel="Bytes per team-step",ylabel="Locked-test return per episode")
    b.set_title("b   Observed trade-off | seed 17",loc="left")
    save(fig,out,"fig3_training_and_pareto")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False,"legend.frameon":False})
    paired=a.root/"paired"
    results=read(paired/"result.json")
    if not results["plot_eligible"]:
        return
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[read(paired/f"{i:03}.json")["signaling_gate"] for i in range(128)]
    selection=dict(same_frame=same_frame(rows,a.out),swaps=edge_swap(read(paired/"swaps.json"),a.out))
    performance(a.root,results,a.out)
    (a.out/"selected_frames.json").write_text(json.dumps(selection,indent=2)+"\n")


if __name__=="__main__":
    main()
