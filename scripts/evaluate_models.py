"""Re-evaluates stored DQN models on the 20 test episodes and writes results/derived/<config>.json.

For each trained model (one per seed) it records the mean over the test episodes of
  plain   : the stored policy, with the service-gap metrics (starved share, users waiting 100 slots or more)
  low     : the same policy with every transmission at P_low              (Table II, lower part)
  masked  : the same policy with users holding no packets excluded         (Section VI-A)
and, for the configurations of Table IX, the share of P_low decisions by channel and critical queue.
It also checks that the plain policy reproduces the stored test results.

Usage: python scripts/evaluate_models.py [config ...]
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "code"))
import spa_dqn as S

GAPS = ["dqn_proposed", "shared", "starvation_0", "starvation_0.25", "starvation_4", "kcrit_2.5", "kcrit_10", "knorm_1", "knorm_4",
        "beta_0.5", "beta_0.99", "capped_light_age_L0.5", "capped_light_age_L0.7", "shared_capped_L0.5", "shared_capped_L0.7"]
LOW_MASKED = {"dqn_proposed": [16], "shared": [16]}
POWER = {"dqn_proposed": 16, "shared": 16, "capped_light_age_L0.5": 16, "capped_light_age_L0.7": 16,
         "shared_capped_L0.5": 16, "shared_capped_L0.7": 16}


def mean_lists(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def power_records(cfg, q):
    rec = []
    for sd in S.TEST_SEEDS:
        S.set_seed(sd); env = S.Env(cfg); s = env.reset()
        for _ in range(cfg.steps):
            a = int(np.argmax(q.forward(s[None, :].astype(np.float32))[0])); u = a % cfg.n
            tot = len(env.qh[u]) + len(env.ql[u])
            same = int(min(tot, env.dmax(cfg.p_low)[u]) == min(tot, env.dmax(cfg.p_high)[u]))
            rec.append((10 * np.log10(max(env.sinr_h[u], 1e-12)), len(env.qh[u]), int(a // cfg.n == 0), same))
            s, _, _ = env.step(a)
    return rec


def config(name):
    out = {"config": name, "models": {}}
    power = []
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "dqn", name, "*.json"))):
        d, cfg, q = S.load_model(path); n = cfg.n; key = f"N{n}_s{d['seed']}"
        m = {}
        if name in GAPS:
            rows = [S.run_episode_gaps(cfg, S.policy_factory(q, cfg)(), sd) for sd in S.TEST_SEEDS]
            m["plain"] = mean_lists(rows)
            stored = {k: float(np.nanmean(v)) for k, v in d["test"].items()}
            m["reproduces_stored"] = all(abs(m["plain"][k] - stored[k]) <= 1e-9 * max(1.0, abs(stored[k])) for k in stored if k in m["plain"])
        if n in LOW_MASKED.get(name, []):
            for v, kw in (("low", dict(low=True)), ("masked", dict(masked=True))):
                fac = S.policy_factory(q, cfg, **kw)
                m[v] = mean_lists([S.run_episode(cfg, fac(), sd) for sd in S.TEST_SEEDS])
        if POWER.get(name) == n:
            r = power_records(cfg, q); power += r
            m["p_low_share"] = float(np.mean([x[2] for x in r]))
        out["models"][key] = m
        print(name, key, flush=True)
    if power:
        R = np.array(power, float)
        st = np.digitize(R[:, 0], np.quantile(R[:, 0], [1 / 3, 2 / 3])); qt = np.digitize(R[:, 1], np.quantile(R[:, 1], [1 / 3, 2 / 3]))
        out["power_policy"] = {
            "p_low_by_channel_and_queue": [[float(R[(st == i) & (qt == j), 2].mean()) for j in range(3)] for i in range(3)],
            "p_low_overall": float(R[:, 2].mean()), "p_low_serves_as_many_as_p_high": float(R[:, 3].mean()), "decisions": int(len(R))}
    return out


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results", "derived"), exist_ok=True)
    for name in sys.argv[1:] or sorted(set(GAPS) | set(LOW_MASKED) | set(POWER)):
        json.dump(config(name), open(os.path.join(ROOT, "results", "derived", f"{name}.json"), "w"), indent=1)
