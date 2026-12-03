"""Render the three native DOP Listener–Speaker figures from locked traces."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_listener_diagnostics import ACTS, ARMS, field, same_frame, save


STYLES = {
    "zero": ("#71767A", "o", ":"),
    "full": ("#243C56", "D", "--"),
    "full500": ("#516D83", "d", ":"),
    "full800": ("#243C56", "D", "--"),
    "random2": ("#CA8A37", "^", "--"),
    "sms2": ("#567B60", "s", "-."),
    "tarmac": ("#397D96", "P", "--"),
    "t2mac": ("#786BA2", "X", "-."),
    "signaling_gate": ("#A34263", "*", "-"),
}

LABELS = dict(ARMS, full500="FullComm (500k)", full800="FullComm (800k)",
              tarmac="TarMAC", t2mac="T2MAC")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings():
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.linewidth": .7, "legend.frameon": False})


def rows_from_log(path, key):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            value = json.loads(line)
            if "steps" in value and key in value:
                rows.append((value["steps"], value[key]))
    return np.asarray(rows, dtype=float)


def pruning_panel(row, out):
    fig, (bar, grid) = plt.subplots(1, 2, figsize=(7.3, 3.4), layout="constrained")
    i = row["listener"]
    x = np.arange(len(ACTS))
    display = (("sms2", "SMS-2 · 2 coordinates"), ("signaling_gate", "SignalingGate · paired coordinate"))
    for j, (arm, name) in enumerate(display):
        data = row[arm]
        color, mark, style = STYLES[arm]
        actions = np.asarray(data["policy"])[i]
        bars = bar.bar(x+(j-.5)*.36, actions, width=.35, color=color, label=name)
        sampled = bars[data["actions"][0][i]]
        sampled.set_edgecolor("#1C232B")
        sampled.set_linewidth(1.15)
        points = np.asarray(data["trajectory"])[:, i]
        grid.plot(points[:, 1], points[:, 0], color=color, marker=mark, ms=5, lw=1.6,
                  linestyle=style)
        grid.annotate(f"t+{len(points)-1}", tuple(points[-1, ::-1]), xytext=((8, -9) if j else (-17, 8)),
                      textcoords="offset points", color=color, fontsize=7)
    bar.set(xticks=x, xticklabels=ACTS, ylabel="Native action probability", ylim=(0, 1.08))
    bar.set_title("a   Same input state, different delivered coordinates", loc="left")
    bar.legend(fontsize=6.6, loc="upper left")
    bar.text(.02, -.18, "Outlined bars show the sampled actions.", transform=bar.transAxes, fontsize=7)
    field(grid)
    target = row["speakers"][i]
    start = row["listeners"][i]
    grid.scatter(target[1], target[0], marker="*", s=103, facecolor="#F4DAA0", edgecolor="#242424", zorder=2)
    grid.scatter(start[1], start[0], marker="o", s=37, facecolor="white", edgecolor="#222222", zorder=4)
    grid.annotate("Target", tuple(target[::-1]), xytext=(4, -12), textcoords="offset points", fontsize=7)
    grid.annotate("Start", tuple(start[::-1]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    # Use the smallest visible patch containing both paths and the target.
    coords = np.concatenate([np.asarray(row[a]["trajectory"])[:, i] for a, _ in display]+[np.array([target])])
    low, high = coords.min(0)-1, coords.max(0)+1
    grid.set(xlim=(max(-.5, low[1]-.5), min(14.5, high[1]+.5)),
             ylim=(min(14.5, high[0]+.5), max(-.5, low[0]-.5)))
    grid.set_title(f"b   Next 5 steps | listener {i}, step {row['step']+1}", loc="left")
    save(fig, out, "fig2_edge_pruning_compare")


def pareto(ax, points, spread=False):
    coords = {a: (r["bytes_per_team_step"], r["mean_return"]) for a, r in points.items()}
    horizon = sorted({p for p in coords.values() if not any(q != p and q[0] <= p[0] and q[1] >= p[1]
                                                          for q in coords.values())})
    if len(horizon) > 1:
        ax.plot(*zip(*horizon), color="#9B9B9B", linewidth=.8, linestyle=":", zorder=0)
    for arm, point in coords.items():
        color, mark, _ = STYLES[arm]
        err = (dict(xerr=points[arm]["bytes_std"], yerr=points[arm]["return_std"],
                    elinewidth=.7, capsize=2) if spread else {})
        ax.errorbar(*point, fmt=mark, color=color, ms=8 if arm == "signaling_gate" else 5,
                    label=LABELS[arm], **err)
    ax.set(xlabel="Bytes per team-step", ylabel="Locked-test return per episode")
    ax.margins(x=.10, y=.14)


def training(root, historical, out):
    fig, (trend, scatter) = plt.subplots(1, 2, figsize=(7.3, 3.55), layout="constrained")
    anchors = read(historical/"paired/result.json")["arms"]
    points = {**anchors, **read(root/"listener/paired/result.json")}
    for arm in points:
        past = arm in anchors
        file = (historical if past else root/"listener")/f"{arm}.log"
        curve = rows_from_log(file, "score" if past else "mean_return")
        color, _, line = STYLES[arm]
        trend.plot(curve[:, 0]/1e6, curve[:, 1], color=color, linestyle=line, linewidth=1.05)
    trend.set(xlabel="Environment steps (millions)", ylabel="Development return per episode")
    trend.set_title("a   DOP learning curves", loc="left")
    pareto(scatter, points)
    scatter.set_title("b   Measured return and communication", loc="left")
    scatter.legend(fontsize=7, loc="lower right")
    save(fig, out, "fig3_training_and_pareto")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("historical", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    args.out.mkdir(exist_ok=True, parents=True)
    traces = read(args.root/"ls_signal_audit/frames.json")
    replay = read(args.root/"ls_signal_audit/selected_pruning_frame.json")
    selected = same_frame(traces, args.out, field_name="action_logits", label="Logit", prefer_arrival=True)
    if selected is None:
        raise RuntimeError("No successful locked frame")
    pruning_panel(replay, args.out)
    training(args.root, args.historical, args.out)
    (args.out/"selected_frames.json").write_text(json.dumps(
        dict(same_frame=selected, pruning={k: replay[k] for k in ("seed", "step", "listener")}), indent=2)+"\n")
