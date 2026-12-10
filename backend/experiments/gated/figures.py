"""
Figures for the gated hybrid results (plan: "Figures"), from results/P4.json and
results/p4_predictions_seed0.csv.

    PYTHONPATH=. python experiments/gated/figures.py --results experiments/gated/results --out experiments/gated/figures
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed colour per method (follows the method, never its rank)
COLOR = {"gated_G1": "#257de0", "hybrid": "#f47230", "physics_G0": "#00b894", "fallback_alone": "#f2a600",
         "gated_G0": "#ee7fac", "oracle_gate": "#9c9c9c"}
LABEL = {"gated_G1": "Gated hybrid (learned gate)", "hybrid": "Hybrid solver alone",
         "physics_G0": "Hybrid + leave-one-out (rule)", "fallback_alone": "DeepSets alone",
         "gated_G0": "Gated hybrid (rule gate)", "oracle_gate": "Gate that knows the true error (reference)"}
BRANCH = {"hybrid": ("#257de0", "hybrid + residual"), "loo": ("#00b894", "leave-one-out + residual"),
          "none": ("#f47230", "DeepSets fallback")}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150})


def err(df, k):
    e = np.hypot(df[f"{k}_x"] - df.label_x, df[f"{k}_y"] - df.label_y).to_numpy()
    return np.where(df[f"{k}_answered"].to_numpy() == 1, e, np.inf)


def f2_cdf(df, out):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for k in ("hybrid", "physics_G0", "fallback_alone", "gated_G1", "oracle_gate"):
        if f"{k}_x" not in df:
            continue
        e = np.sort(err(df, k)) * 100
        y = np.arange(1, len(e) + 1) / len(e)
        ax.plot(e, y, lw=2, color=COLOR[k], ls="--" if k == "oracle_gate" else "-", label=LABEL[k])
    ax.axvline(10, color=INK2, lw=1, ls=":"); ax.text(10.5, 0.03, "10 cm", color=INK2)
    ax.set_xscale("log"); ax.set_xlim(0.3, 300); ax.set_ylim(0, 1)
    ax.set_xlabel("horizontal error (cm, log scale)"); ax.set_ylabel("share of all poses")
    ax.set_title("Error on 8 unseen rooms (a pose with no answer counts as a miss)", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "F2_error_cdf.png")); plt.close(fig)


def f3_by_leds(df, out):
    groups = [("4 LEDs", df.leds_detected == 4), ("3 LEDs", df.leds_detected == 3), ("2 or fewer", df.leds_detected <= 2)]
    methods = ["hybrid", "physics_G0", "gated_G1"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.26
    for i, k in enumerate(methods):
        v = [100 * np.mean(err(df[m], k) < 0.10) for _, m in groups]
        b = ax.bar(np.arange(3) + (i - 1) * w, v, w - 0.03, color=COLOR[k], label=LABEL[k])
        ax.bar_label(b, fmt="%.0f", fontsize=8, color=INK, padding=2)
    ax.set_xticks(range(3), [f"{g}\n({100 * m.mean():.0f}% of poses)" for g, m in groups])
    ax.set_ylabel("% of poses within 10 cm"); ax.set_ylim(0, 105)
    ax.set_title("Share within 10 cm by how many LEDs the phone hears", loc="left", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right"); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "F3_by_leds_detected.png")); plt.close(fig)


def _size(e):
    return 10 + 120 * np.clip(e / 0.10, 0, 3)      # 10 cm error = 130 pt^2, capped at 30 cm


def f4_floor_map(df, out, room=None):
    if room is None:   # the room where the leave-one-out branch is used most (shows all three branches)
        room = df.groupby("meta_room").gated_G1_branch.apply(lambda s: (s == "loo").mean()).idxmax()
    d = df[df.meta_room == room]
    e = err(d, "gated_G1")
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for b, (c, lab) in BRANCH.items():
        m = (d.gated_G1_branch == b).to_numpy()
        if m.any():
            ax.scatter(d.label_x[m], d.label_y[m], s=_size(e[m]), color=c, alpha=0.75,
                       edgecolor="white", linewidth=0.6, label=f"{lab} ({100 * m.mean():.0f}%)")
    big = e > 0.10
    ax.scatter(d.label_x[big], d.label_y[big], s=_size(e[big]), facecolor="none",
               edgecolor=INK, linewidth=0.8, label="error over 10 cm (ring)")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"Unseen room '{room}': branch per pose\nmarker size = error (capped at 30 cm)", loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "F4_floor_map.png")); plt.close(fig)
    return room


def f5_gate(res, out):
    imp = res["result"]["gate_importance"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    for ax, (g, title) in zip(axes, (("a", "Gate A: trust the hybrid fix?"), ("b", "Gate B: trust the leave-one-out fix?"))):
        items = list(imp[g].items())[:8][::-1]
        ax.barh([k.replace("gate_", "") for k, _ in items], [v for _, v in items], color="#257de0", height=0.6)
        ax.set_title(title, loc="left", fontsize=10); ax.set_xlabel("drop in ROC AUC when shuffled")
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "F5_gate_importance.png")); plt.close(fig)


def f6_sigma(res, out):
    r = res["result"]["runs"][0]["all"]
    ks = [k for k in ("gated_G1", "fallback_alone") if "inside_1sigma" in r[k]]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(2)
    for i, k in enumerate(ks):
        v = [100 * r[k]["inside_1sigma"], 100 * r[k]["inside_2sigma"]]
        b = ax.bar(x + (i - 0.5) * 0.3, v, 0.27, color=COLOR[k], label=LABEL[k])
        ax.bar_label(b, fmt="%.0f", fontsize=8, padding=2)
    for xi, ideal in zip(x, (39.3, 86.5)):
        ax.plot([xi - 0.35, xi + 0.35], [ideal, ideal], color=INK, lw=1.5, ls="--")
    ax.plot([], [], color=INK, ls="--", label="ideal (calibrated)")
    ax.set_xticks(x, ["inside 1 sigma", "inside 2 sigma"]); ax.set_ylabel("% of poses"); ax.set_ylim(0, 105)
    ax.set_title("Is the reported uncertainty honest?", loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "F6_sigma_calibration.png")); plt.close(fig)


def f7_rooms(res, out):
    pr = res["result"]["runs"][0]["slices"]["per_room"]
    rooms = sorted(pr, key=lambda r: pr[r]["gated_G1"]["good_of_all"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    y = np.arange(len(rooms))
    h = [100 * pr[r]["hybrid"]["good_of_all"] for r in rooms]
    g = [100 * pr[r]["gated_G1"]["good_of_all"] for r in rooms]
    ax.hlines(y, h, g, color=GRID, lw=3)
    ax.scatter(h, y, s=50, color=COLOR["hybrid"], label=LABEL["hybrid"], zorder=3, edgecolor="white")
    ax.scatter(g, y, s=50, color=COLOR["gated_G1"], label=LABEL["gated_G1"], zorder=3, edgecolor="white")
    ax.set_yticks(y, rooms); ax.set_xlabel("% of poses within 10 cm"); ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_title("Every unseen room, before and after the cascade", loc="left", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "F7_per_room.png")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.results, "p4_predictions_seed0.csv"))
    res = json.load(open(os.path.join(a.results, "P4.json")))
    f2_cdf(df, a.out); f3_by_leds(df, a.out); room = f4_floor_map(df, a.out)
    f5_gate(res, a.out); f6_sigma(res, a.out); f7_rooms(res, a.out)
    print("figures written to", a.out, "(floor map room:", room + ")")


if __name__ == "__main__":
    main()
