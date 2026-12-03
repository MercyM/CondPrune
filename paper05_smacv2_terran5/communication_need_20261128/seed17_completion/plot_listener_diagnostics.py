"""Render Listener–Speaker figures from the archived locked-rollout data."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.ticker import MaxNLocator


COLORS = ["#33778A", "#934B69", "#A26432", "#667D4B"]
ARMS = {"zero": "0-Comm", "full": "FullComm", "random2": "Random-2",
        "sms2": "SMS-2", "signaling_gate": "SignalingGate"}
ACTS = ["Stay", "North", "South", "West", "East"]


def save(fig, directory, stem):
    fig.savefig(directory/f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(directory/f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def field(ax, size=15):
    ax.set(xlim=(-.5, size-.5), ylim=(size-.5, -.5), aspect="equal", xlabel="Column", ylabel="Row")
    ax.set_xticks(range(0, size, 3))
    ax.set_yticks(range(0, size, 3))
    ax.set_xticks(np.arange(-.5, size), minor=True)
    ax.set_yticks(np.arange(-.5, size), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="#E9E9E7", linewidth=.45)


def same_frame(rows, directory, field_name="q", label="Q", prefer_arrival=False):
    candidates = []
    for row in rows:
        for frame in row["frames"]:
            successes = sum(x == y for x, y in zip(frame["listeners"], frame["speakers"]))
            if prefer_arrival:
                after = len(frame["arrived"])
                if after > successes:
                    candidates.append((after, row, frame))
            elif successes:
                candidates.append((successes, row, frame))
    if not candidates:
        return None
    def visible_edges(candidate):
        _, _, frame = candidate
        return sum(frame["listeners"][i] != frame["speakers"][j]
                   for i, j in zip(*np.nonzero(frame["edges"])))

    matches, run, frame = max(candidates, key=lambda x: (x[0], visible_edges(x)) if prefer_arrival else x[0])
    fig = plt.figure(figsize=(7.3, 3.65), layout="constrained")
    ax = fig.add_subplot(121)
    state = fig.add_subplot(122, projection="3d")
    field(ax)
    ax.set_title(f"a   Grid and delivered packets | step {frame['step']+1}", loc="left")
    # Components are computed from the observed, directed delivery graph.
    links = np.asarray(frame["edges"], dtype=bool)
    graph = {key: set() for key in range(8)}
    for i, j in zip(*np.nonzero(links)):
        graph[i].add(4+j)
        graph[4+j].add(i)
    points = np.asarray(frame["listeners"]+frame["speakers"])[:, ::-1]
    assigned = set()
    groups = {}
    for listener in range(4):
        if listener in assigned:
            continue
        component = {listener}
        frontier = [listener]
        while frontier:
            new = graph[frontier.pop()] - component
            component.update(new)
            frontier.extend(new)
        assigned.update(component)
        for key in component:
            if key < 4:
                groups[key] = listener
        if len(component) > 1:
            places = points[sorted(component)]
            low, high = places.min(axis=0), places.max(axis=0)
            spread = (high-low+1.5) * 1.25
            enclosure = Ellipse((low+high)/2, *spread, linewidth=.7, edgecolor=COLORS[listener],
                                facecolor="none", linestyle="--", alpha=.65, zorder=1)
            ax.add_patch(enclosure)
    sc = ax.scatter(np.asarray(frame["speakers"])[:, 1], np.asarray(frame["speakers"])[:, 0],
                    c=frame["signal"], cmap="viridis", norm=Normalize(0, 1), s=47, marker="s",
                    edgecolor="#202825", linewidth=.5, zorder=5, label="Speaker")
    for i, (r, c) in enumerate(frame["listeners"]):
        color = COLORS[groups[i]]
        ax.scatter(c, r, facecolor="#FEFEFE", edgecolor=color, s=59, zorder=6)
        ax.annotate(f"L{i}", (c, r), xytext=(5, -6), textcoords="offset points", color=color, zorder=7)
        for j, delivered in enumerate(frame["edges"][i]):
            if not delivered:
                continue
            y, x = frame["speakers"][j]
            if (y, x) == (r, c):
                continue
            ax.add_patch(FancyArrowPatch((x, y), (c, r), arrowstyle="-|>", mutation_scale=8,
                                         shrinkA=5, shrinkB=5, linewidth=.65+1.1*frame["signal"][j],
                                         color=color, alpha=.67, connectionstyle="arc3,rad=.10"))
    for i, (r, c) in enumerate(frame["speakers"]):
        ax.annotate(f"S{i}", (c, r), xytext=(3, 5), textcoords="offset points", zorder=7, color="#181B21")
    fig.colorbar(sc, ax=ax, fraction=.04, pad=.02, label="FP16 signal")
    timing = " after this action" if prefer_arrival else ""
    ax.text(.02, -.21, f"Start {run['seed']} | {matches}/4 listeners at target{timing}",
            transform=ax.transAxes, fontsize=7)

    # Fit one PCA basis on all held-out frames, then project this very frame.
    q = np.asarray([f[field_name] for row in rows for f in row["frames"]], dtype=np.float64)
    q -= q.mean(axis=-1, keepdims=True)
    flat = q.reshape(-1, q.shape[-1])
    mean = flat.mean(axis=0)
    _, _, directions = np.linalg.svd(flat-mean, full_matrices=False)
    f_q = np.asarray(frame[field_name], dtype=np.float64)
    top = np.sort(np.where(frame["legal"], f_q, -np.inf), axis=-1)
    margin = top[:, -1] - top[:, -2]
    proj = (f_q-f_q.mean(axis=-1, keepdims=True)-mean) @ directions[:2].T
    for i in range(len(proj)):
        state.scatter(proj[i, 0], proj[i, 1], margin[i], color=COLORS[groups[i]], s=37, depthshade=False)
        state.text(proj[i, 0], proj[i, 1], margin[i], f" L{i}", fontsize=8)
    state.set(xlabel=f"{label} PC 1", ylabel=f"{label} PC 2")
    for axis in (state.xaxis, state.yaxis, state.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    state.text2D(.98, .86, f"Z: top-two legal {label.lower()} gap", ha="right", transform=state.transAxes, fontsize=7)
    state.set_title("b   Action space | the same four listeners", loc="left")
    state.view_init(22, -54)
    save(fig, directory, "fig1_same_frame_3d_grouping")
    return {"seed": run["seed"], "step": frame["step"], "paired_listeners": matches}


def swap_panels(rows, directory):
    frames = {}
    for condition in ("far", "near"):
        eligible = [(r["seed"], r["swaps"][condition]) for r in rows if condition in r["swaps"]]
        if eligible:
            frames[condition] = next((pair for pair in eligible if
                                      pair[1]["matched"]["action"] != pair[1]["distractor"]["action"]), eligible[0])
    if not frames:
        return {}
    fig, panels = plt.subplots(2, len(frames), squeeze=False, figsize=(7.3, 5.3), layout="constrained")
    for col, (condition, (seed, s)) in enumerate(frames.items()):
        bars, grid = panels[:, col]
        x = np.arange(len(ACTS))
        for j, name in enumerate(("matched", "distractor")):
            b = s[name]
            bars.bar(x + (j-.5)*.36, b["preferences"], width=.36, label=name.title(), color=COLORS[j])
            loc = np.asarray(b["trajectory"])[:, s["listener"]]
            grid.plot(loc[:, 1], loc[:, 0], marker=("o", "s")[j], markersize=4, color=COLORS[j], linewidth=1.35,
                      label=f"{name.title()} ({len(loc)-1} steps)")
            grid.scatter(loc[-1, 1], loc[-1, 0], marker=("o", "s")[j], s=29, edgecolor="#222222",
                         facecolor=COLORS[j], zorder=5, linewidth=.5)
        label = "Far from paired speaker" if condition == "far" else "Adjacent to paired speaker"
        bars.set_title(f"{chr(97+col)}   {label}", loc="left")
        bars.set(xticks=x, xticklabels=ACTS, ylabel="Softmax(Q) for display", ylim=(0, 1))
        bars.legend(loc="upper right", fontsize=7)
        field(grid)
        p = s["speakers"][s["listener"]]
        grid.scatter(p[1], p[0], marker="*", s=86, color="#202825", label="Paired target", zorder=6)
        grid.set_title(f"{chr(97+col+len(frames))}   Listener {s['listener']} | seed {seed}, step {s['step']+1}", loc="left")
        grid.legend(fontsize=6, loc="upper right")
    save(fig, directory, "fig2_edge_swap_reversal")
    return {key: {"seed": seed, "step": f["step"], "listener": f["listener"],
                  "action_changed": f["matched"]["action"] != f["distractor"]["action"]}
            for key, (seed, f) in frames.items()}


def training_and_pareto(root, summary, directory):
    fig, (train, pareto) = plt.subplots(1, 2, figsize=(7.3, 3.45), layout="constrained")
    data = [json.loads(line) for line in (root/"signaling_gate.log").read_text().splitlines() if line.startswith("{")]
    train.plot([r["steps"]/1e6 for r in data], [r["score"] for r in data], color=COLORS[0],
               linewidth=1.1, label="Training return")
    traffic = train.twinx()
    curve = summary["bandwidth_curve"]
    if curve:
        traffic.plot([r["steps"]/1e6 for r in curve], [r["bytes_per_team_step"] for r in curve],
                     color=COLORS[1], marker="o", markersize=2.5, linestyle="--", label="Checkpoint traffic")
    train.axvline(.1, color="#999999", linestyle=":", linewidth=.8, zorder=0)
    train.set(xlabel="Environment steps (millions)", ylabel="Training return per episode")
    traffic.set_ylabel("Development bytes per team-step", color=COLORS[1])
    train.set_title("a   Return and checkpoint traffic", loc="left")
    handles1, labels1 = train.get_legend_handles_labels()
    handles2, labels2 = traffic.get_legend_handles_labels()
    train.legend(handles1+handles2, labels1+labels2, fontsize=7, loc="center left")
    points = {a: (m["bytes_per_team_step"], m["mean_return"]) for a, m in summary["arms"].items()}
    frontier = sorted([p for p in points.values() if not any(q[0] <= p[0] and q[1] >= p[1] and q != p
                                                          for q in points.values())])
    if len(frontier) > 1:
        pareto.step(*zip(*frontier), where="post", color="#767B80", linewidth=.8, linestyle="--")
    styles = {"zero": ("o", "#646B72"), "full": ("D", "#535A61"), "random2": ("v", COLORS[2]),
              "sms2": ("s", COLORS[3]), "signaling_gate": ("*", COLORS[1])}
    offsets = {"zero": (5, 4), "full": (-4, 5), "random2": (5, 6), "sms2": (5, -11), "signaling_gate": (-7, -8)}
    for arm, (x, y) in points.items():
        mark, color = styles[arm]
        pareto.scatter(x, y, color=color, marker=mark, s=73 if arm=="signaling_gate" else 40)
        dx, dy = offsets[arm]
        pareto.annotate(ARMS[arm], (x, y), xytext=(dx, dy), ha="left" if dx>0 else "right",
                        textcoords="offset points", fontsize=7)
    pareto.margins(x=.15, y=.2)
    pareto.set(xlabel="Bytes per team-step", ylabel="Mean locked-test return")
    pareto.set_title("b   Measured trade-off | seed 17", loc="left")
    save(fig, directory, "fig3_training_and_pareto")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False})
    raw = args.root/"evaluation"
    results = json.loads((raw/"result.json").read_text())
    traces = [json.loads((raw/f"{i:03d}.json").read_text())["signaling_gate"] for i in range(128)]
    args.out.mkdir(exist_ok=True, parents=True)
    examples = {"same_frame": same_frame(traces, args.out), "swap_frames": swap_panels(traces, args.out)}
    training_and_pareto(args.root, results, args.out)
    (args.out/"selected_frames.json").write_text(json.dumps(examples, indent=2)+"\n")


if __name__ == "__main__":
    main()
