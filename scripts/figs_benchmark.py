"""Figs. 4, 5 and 6: all schedulers at N = 16, Load = 0.9. Reads results/dqn and results/rules/A16_0.9.json.
Output: figures/fig4_throughput.jpg, figures/fig5_loss.jpg, figures/fig6_fairness_energy.jpg"""
import glob, json, os, sys
import numpy as np
from scipy import stats
import matplotlib.patches as mpatches

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from figstyle import plt, add_frame

RULES = json.load(open(os.path.join(ROOT, "results", "rules", "A16_0.9.json")))
NU = RULES["selected_nu"]; M = ["tput", "cplr", "nplr", "jain", "energy"]


def ci(x):
    x = np.array(x, float); return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def dqn(name):
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "results", "dqn", name, f"{name}_N16_s*.json")))]
    return {m: ci([np.nanmean(r["test"][m]) for r in runs]) for m in M}


def rule(key):
    return {m: tuple(RULES["rules"][key]["summary"][m]) for m in M}


ML, EX = f"M-LWDF (ν = {NU['mlwdf']:g})", f"EXP/PF (ν = {NU['exppf']:g})"
D = {"DQN (proposed)": dqn("dqn_proposed"), "Shared DQN": dqn("shared"), "Max-Weight": rule("mw"), "LCQ": rule("lcq"),
     ML: rule(f"mlwdf_nu{NU['mlwdf']:g}"), EX: rule(f"exppf_nu{NU['exppf']:g}"), "W-PF": rule("wpf"),
     "Round Robin": rule("rr"), "Random": rule("random"), "Max-SNR": rule("maxsnr")}
ORDER = list(D)
FAM = dict(zip(ORDER, ["learn", "learn2", "queue", "queue", "delay", "delay", "conv", "conv", "conv", "conv"]))
COL = {"learn": "#1b4f9c", "learn2": "#4a90d9", "queue": "#e07b39", "delay": "#7b5ea7", "conv": "#b0b0b0"}
LEG = [("DQN schedulers", "learn"), ("Queue-aware rules", "queue"), ("Delay-aware rules", "delay"), ("Other rules", "conv")]
FMT = {"tput": lambda v: f"{v:.0f}", "nplr": lambda v: f"{v:.0f}", "jain": lambda v: f"{v:.2f}", "energy": lambda v: f"{v:.0f}",
       "cplr": lambda v: f"{v:.2f}" if v < 1 else f"{v:.1f}" if v < 10 else f"{v:.0f}"}


def hbar(ax, key, xmax, scale=1.0, labels=True):
    y = np.arange(len(ORDER))[::-1]
    m = np.array([D[n][key][0] for n in ORDER]) * scale; e = np.array([D[n][key][1] for n in ORDER]) * scale
    ax.barh(y, m, xerr=e, height=0.7, color=[COL[FAM[n]] for n in ORDER], error_kw=dict(lw=0.6, capsize=1.2, ecolor="#444444"))
    for yi, mi, ei, n in zip(y, m, e, ORDER):
        ax.text(mi + ei + xmax * 0.015, yi, FMT[key](mi), va="center", fontsize=7, color="#222222",
                fontweight="bold" if FAM[n] == "learn" else "normal")
    ax.set_xlim(0, xmax); ax.set_ylim(-0.6, len(ORDER) - 0.4); ax.set_yticks(y)
    if labels:
        ax.set_yticklabels(ORDER)
        for t, n in zip(ax.get_yticklabels(), ORDER):
            if FAM[n] == "learn": t.set_fontweight("bold")
    else:
        ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)


def legend(fig, y, ncol):
    fig.legend(handles=[mpatches.Patch(color=COL[g], label=l) for l, g in LEG], loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol, frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.2)


def fig4():
    fig, ax = plt.subplots(figsize=(2.55, 2.85)); hbar(ax, "tput", 175); ax.set_xlabel("Throughput (Mbps)"); legend(fig, -0.03, 2)
    return fig


def fig_pair(k1, x1, lab1, k2, x2, lab2, s2=1.0):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.75), gridspec_kw=dict(wspace=0.08))
    hbar(a, k1, x1); a.set_xlabel(lab1); hbar(b, k2, x2, scale=s2, labels=False); b.set_xlabel(lab2)
    a.set_title("(a)", loc="left", fontweight="bold"); b.set_title("(b)", loc="left", fontweight="bold"); legend(fig, -0.04, 4)
    return fig


if __name__ == "__main__":
    out = os.path.join(ROOT, "figures"); os.makedirs(out, exist_ok=True)
    figs = (("fig4_throughput", fig4), ("fig5_loss", lambda: fig_pair("cplr", 90, "Critical packet loss, C-PLR (%)", "nplr", 105, "Routine packet loss, N-PLR (%)")),
            ("fig6_fairness_energy", lambda: fig_pair("jain", 1.12, "Jain's fairness index", "energy", 60, "Transmit energy per episode (mJ)", s2=1000)))
    for name, f in figs:
        path = os.path.join(out, f"{name}.jpg"); fig = f(); fig.savefig(path, pil_kwargs={"quality": 95}); plt.close(fig); add_frame(path); print("written", path)
