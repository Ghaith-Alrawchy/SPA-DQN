"""Evaluates every rule-based scheduler on the 20 test episodes of each setting and writes results/rules/<setting>.json.

The priority factor nu of M-LWDF and EXP/PF is chosen per setting from {1, 2, 5, 10, 20} on the five validation
episodes (lowest critical loss; ties go to the lower routine loss). All rules transmit at P_high; the *_low entries
transmit at P_low. Under the capped rate model LCQ and Max-Weight subtract the packets served since the last queue
report (lcq_ga, mw_ga).

Usage: python scripts/run_rules.py [setting ...]       (default: all settings)
"""
import dataclasses, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import spa_dqn as S

CAPPED = dict(mcs_cap=7.4063, dist_mode="uniform_area", bsr_delay=3, bsr_quant=4)
SETTINGS = {f"A{n}_0.9": dict(n=n, load=0.9) for n in (4, 16, 20, 24, 28, 32)}
SETTINGS.update({f"B16_{L}": dict(n=16, load=L, **CAPPED) for L in (0.35, 0.5, 0.7, 0.9)})
SETTINGS["B32_0.25"] = dict(n=32, load=0.25, **CAPPED)
NU = (1.0, 2.0, 5.0, 10.0, 20.0)


def run(cfg, name, seeds=S.TEST_SEEDS, **kw):
    rows = [S.run_episode_gaps(cfg, S.heuristic_factory(name, cfg, **kw)(), sd) for sd in seeds]
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def summary(lists):
    out = {}
    for k, v in lists.items():
        v = np.asarray(v, float); v = v[~np.isnan(v)]
        h = 0.0
        if len(v) > 1:
            from scipy import stats
            h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
        out[k] = [float(v.mean()), h]
    return out


def setting(tag):
    kw = SETTINGS[tag]; capped = tag.startswith("B")
    cfg = dataclasses.replace(S.Cfg(), **kw)
    res = {"setting": tag, "cfg": dataclasses.asdict(cfg), "selected_nu": {}, "validation_cplr": {}, "rules": {}}
    names = ["random", "rr", "maxsnr", "rr_masked", "maxsnr_masked", "wpf", "lcq", "mw"] + (["lcq_ga", "mw_ga"] if capped else [])
    lows = ["wpf", "lcq", "mw"] + (["lcq_ga", "mw_ga"] if capped else [])
    jobs = [(nm, nm, {}) for nm in names] + [(nm + "_low", nm + "_low", {}) for nm in lows]
    for rule in ("mlwdf", "exppf"):
        val = {}
        for a in NU:
            v = run(cfg, rule, seeds=S.VAL_SEEDS, a=a); val[a] = (float(np.mean(v["cplr"])), float(np.mean(v["nplr"])))
        best = min(NU, key=lambda a: val[a])
        res["selected_nu"][rule] = best; res["validation_cplr"][rule] = {f"{a:g}": val[a][0] for a in NU}
        for a in NU:
            jobs.append((f"{rule}_nu{a:g}", rule, {"a": a}))
        jobs.append((f"{rule}_nu{best:g}_low", rule + "_low", {"a": best}))
    if tag == "A16_0.9":
        jobs += [(f"wpf_psi{w:g}", "wpf", {"wh": float(w)}) for w in (1, 2, 3, 5, 7, 20)]
    for key, nm, kwp in jobs:
        lists = run(cfg, nm, **kwp)
        res["rules"][key] = {"summary": summary(lists), "lists": lists}
        print(tag, key, round(res["rules"][key]["summary"]["cplr"][0], 2), flush=True)
    return res


def random_loads():
    out = {}
    for L in (0.25, 0.5, 0.7, 0.9, 1.2):
        out[f"A16_{L}"] = summary(run(dataclasses.replace(S.Cfg(), n=16, load=L), "random"))
    for L in (0.35, 0.5, 0.7, 0.9):
        out[f"B16_{L}"] = summary(run(dataclasses.replace(S.Cfg(), n=16, load=L, **CAPPED), "random"))
    return out


if __name__ == "__main__":
    out_dir = os.path.join(HERE, "..", "results", "rules"); os.makedirs(out_dir, exist_ok=True)
    tags = sys.argv[1:] or list(SETTINGS) + ["random_loads"]
    for tag in tags:
        r = random_loads() if tag == "random_loads" else setting(tag)
        json.dump(r, open(os.path.join(out_dir, f"{tag}.json"), "w"))
