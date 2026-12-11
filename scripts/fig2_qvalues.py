"""Fig. 2: Q-values of the reference design at N = 32 trained with and without reward normalisation.

Each of the ten trained models of results/dqn/ref_normalised and results/dqn/ref_raw_reward is replayed greedily on the
first test episode. At every decision the script records the mean |Q| over the actions and the distance of the best and
of the worst action from the mean Q-value, as a percentage of the mean |Q|. Output: figures/fig2_qvalues.jpg
"""
import glob, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, HERE)
import spa_dqn as S
from figstyle import plt, add_frame
plt.rcParams["ytick.labelsize"] = 7

BLUE, ORANGE, GREEN, RED = "#1b4f9c", "#e07b39", "#1a9850", "#d73027"
GROUPS = [("Normalised", "ref_normalised", BLUE, GREEN), ("RAW", "ref_raw_reward", ORANGE, RED)]


def replay(name):
    per = []
    paths = glob.glob(os.path.join(ROOT, "results", "dqn", name, "*.json"))
    for path in sorted(paths, key=lambda p: int(p.rsplit("_s", 1)[1][:-5])):
        d, cfg, q = S.load_model(path); S.set_seed(S.TEST_SEEDS[0]); env = S.Env(cfg); s = env.reset()
        acc = {k: [] for k in ("best", "worst", "mean_abs_q")}
        for _ in range(cfg.steps):
            v = q.forward(s[None, :].astype(np.float32))[0].astype(np.float64); m, mag = v.mean(), np.abs(v).mean()
            acc["best"].append(100 * (v.max() - m) / mag); acc["worst"].append(100 * (v.min() - m) / mag); acc["mean_abs_q"].append(mag)
            s, _, _ = env.step(int(np.argmax(v)))
        per.append({k: float(np.mean(x)) for k, x in acc.items()})
    return per


def ci(v):
    v = np.asarray(v, float); return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def sci(v):
    return f"{v:.0f}" if v < 1e3 else f"{v / 1e5:.1f}×10⁵"


def draw(data):
    from matplotlib.patches import Patch
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.3, 2.0), gridspec_kw=dict(wspace=0.7, width_ratios=[1.15, 1]))
    rng = np.random.default_rng(1)
    for i, (lab, key, c, lc) in enumerate(GROUPS):
        v = np.array([r["mean_abs_q"] for r in data[key]]); med = np.median(v)
        a.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=c, zorder=3)
        a.plot([-0.75, i + 0.25], [med, med], color=lc, lw=1.1, ls="--", zorder=2, clip_on=False)
        a.text(-0.68, med * 1.25, sci(med), color=lc, ha="left", va="bottom", fontsize=7, fontweight="bold")
    a.set_xticks([]); a.set_xlim(-0.75, 1.6); a.set_yscale("log"); a.set_ylim(80, 3e6); a.set_ylabel("Mean |Q| per decision")
    for i, (lab, key, c, lc) in enumerate(GROUPS):
        (bm, bc), (wm, wc) = ci([r["best"] for r in data[key]]), ci([r["worst"] for r in data[key]])
        b.bar(i, bm, 0.5, yerr=bc, color=c, error_kw=dict(lw=0.6, capsize=1.5))
        b.bar(i, wm, 0.5, yerr=wc, color=c, alpha=0.55, error_kw=dict(lw=0.6, capsize=1.5))
        b.text(i, bm + bc + 0.12, f"+{bm:.1f}", ha="center", va="bottom", fontsize=7)
        b.text(i, wm - wc - 0.12, f"{wm:.1f}".replace("-", "−"), ha="center", va="top", fontsize=7)
    b.axhline(0, color="black", lw=0.8); b.set_xticks([]); b.set_xlim(-0.6, 1.6); b.set_ylim(-4.6, 4.6)
    b.set_ylabel("Distance from the mean action\n(% of mean |Q|)")
    b.text(1.6, 4.5, "best action", ha="right", va="top", fontsize=7, color="#555555")
    b.text(1.6, -4.5, "worst action", ha="right", va="bottom", fontsize=7, color="#555555")
    fig.legend(handles=[Patch(color=BLUE, label="Normalised reward"), Patch(color=ORANGE, label="RAW reward")],
               loc="lower center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.5)
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.75 if l == "a" else -1.05, 1.02, f"({l})", transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")
    return fig


if __name__ == "__main__":
    data = {key: replay(key) for _, key, _, _ in GROUPS}
    for lab, key, _, _ in GROUPS:
        print(lab, "best %.2f ± %.2f" % ci([r["best"] for r in data[key]]), "worst %.2f ± %.2f" % ci([r["worst"] for r in data[key]]),
              "median |Q| %.4g" % np.median([r["mean_abs_q"] for r in data[key]]))
    out = os.path.join(ROOT, "figures"); os.makedirs(out, exist_ok=True); path = os.path.join(out, "fig2_qvalues.jpg")
    fig = draw(data); fig.savefig(path, pil_kwargs={"quality": 95}); plt.close(fig); add_frame(path)
