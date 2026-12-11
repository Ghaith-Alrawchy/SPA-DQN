"""Semantic-priority-aware DQN MAC scheduling: simulator, schedulers and training.

Single-cell downlink with N users, each holding a critical and a routine queue. In every slot the
scheduler picks one user and a transmit power. The module contains

  Env              the slotted simulator (traffic, channel, queues, reward)
  make_policy      the rule-based schedulers (Random, Round Robin, Max-SNR, W-PF, LCQ, Max-Weight,
                   M-LWDF, EXP/PF)
  QNet, SharedQNet the central Q-network and the shared per-user Q-network
  train_dqn        DQN training with validation-based model selection
  evaluate         the 20 test episodes used for every table

Only numpy is required. Command-line use:

  python spa_dqn.py train --n 16 --name DQN --seed 1
  python spa_dqn.py baselines --n 16 --policies wpf,lcq,mw,mlwdf:a=1,exppf:a=20
  python spa_dqn.py evaluate results/dqn/E4_final/E4_final_N16_s1.json
  python spa_dqn.py aggregate --out results/dqn/E4_final

Settings are changed with --set key=value (see Cfg). The capped rate model of the paper is
  --set mcs_cap=7.4063 dist_mode=uniform_area bsr_delay=3 bsr_quant=4 state_mode=LIGHT_AGE
"""
import os, sys, json, math, time, random, argparse, csv, pickle, glob
from collections import deque
from dataclasses import dataclass, asdict, fields
import numpy as np


# (critical burst mean b, routine rate lambda); users take the profiles in turn
PROFILES = [(10, 6.0), (7, 4.0), (4, 2.0), (2, 1.0)]


@dataclass
class Cfg:
    n: int = 16
    load: float = 0.9
    steps: int = 500
    bw: float = 10e6
    tti: float = 1e-3
    noise_dbm: float = -100.0
    alpha: float = 3.5
    p_high: float = 0.10
    p_low: float = 0.05
    dmin: float = 50.0
    dmax: float = 300.0
    qmax: int = 100
    pkt_bits: int = 2048
    p01: float = 0.3
    p10: float = 0.1

    # reward
    w_low: float = 1.0
    w_high_base: float = 5.0
    pen_mult: float = 5.0
    norm_drop_factor: float = 2.0
    p_base: float = 5.0
    power_mode: str = "price"       # price: energy price lam_e * P / p_high; v1: occupancy penalty of the reference design; static
    lam_e: float = 200.0
    norm_mode: str = "v1"           # v1: divide by max(2 N max(W_high, W_low), 50); raw: no scaling
    starve_max: int = 100
    starve_scale: float = 1.0       # starvation weight omega_s

    # capped rate model
    dist_mode: str = "uniform_d"     # uniform_d: distance uniform; uniform_area: users uniform over the area
    mcs_cap: float = 0.0            # maximum spectral efficiency in bit/s/Hz (0: uncapped)
    bsr_delay: int = 0              # age of the queue reports in slots
    bsr_quant: int = 1              # queue reports rounded down to multiples of this

    # state, actions and variants
    state_mode: str = "LIGHT"       # LIGHT | LIGHT_AGE | FULL | EXTENDED
    n_power: int = 2                # number of power levels (3 dB steps when > 2)
    power_lock: str = "none"        # high / low: every transmission at that power
    loss_mode: str = "loss"         # loss: drop penalties; queue: occupancy penalty instead
    dpen: float = 0.0               # weight of a critical head-of-line delay penalty
    q_equal: bool = False
    q_scale: float = 1.0
    mask_idle_actions: bool = False  # exclude users with empty queues
    rescue_bonus: float = 0.0       # bonus for serving a user that has waited rescue_thresh slots
    rescue_thresh: int = 20
    aqm: bool = False               # extra action: drop the oldest routine packet (4N actions)
    w_high_cap: float = 20.0        # cap of W_high = min(cap, floor(5N/4))

    @property
    def w_high(self): return min(self.w_high_cap, float(int(self.w_high_base * (self.n / 4.0))))

    @property
    def crit_pen(self): return self.w_high * self.pen_mult

    @property
    def norm_pen(self): return self.w_low * self.norm_drop_factor


def cfg_from_kv(kvs, base=None):
    c = base or Cfg()
    types = {f.name: f.type for f in fields(Cfg)}
    for kv in kvs or []:
        k, v = kv.split("=", 1)
        t = types[k]
        setattr(c, k, (v.lower() in ("1", "true", "yes")) if t in (bool, "bool") else
                (int(v) if t in (int, "int") else float(v) if t in (float, "float") else v))
    return c


def ci95(x):
    x = np.asarray([v for v in x if not np.isnan(v)], dtype=np.float64)
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def jain(x):
    x = np.asarray(x, dtype=np.float64); s2 = np.sum(x ** 2)
    return float(np.sum(x) ** 2 / (len(x) * s2)) if s2 > 0 else 0.0


TEST_SEEDS = [42 + 10 * i for i in range(20)]
VAL_SEEDS = [9000 + 10 * i for i in range(5)]


def set_seed(s):
    random.seed(s); np.random.seed(s)


class Env:
    def __init__(self, cfg: Cfg):
        self.c = cfg; n = cfg.n
        self.burst = [max(1, int(PROFILES[i % 4][0] * cfg.load)) for i in range(n)]
        self.lam = [PROFILES[i % 4][1] * cfg.load for i in range(n)]
        self.noise = 10 ** ((cfg.noise_dbm - 30) / 10.0)
        self.norm_db = 10 * math.log10(cfg.p_high * cfg.dmin ** -cfg.alpha / self.noise) + 20.0
        self.qh = [deque() for _ in range(n)]; self.ql = [deque() for _ in range(n)]
        self.tst = [0] * n
        L = max(2, cfg.n_power)
        self.levels = [cfg.p_low, cfg.p_high] if L == 2 else [cfg.p_high * 2.0 ** -(L - 1 - j) for j in range(L)]
        self.action_size = (4 if cfg.aqm else L) * n
        rs, ns = random.getstate(), np.random.get_state()
        self.reset(); self.state_dim = len(self.state())
        random.setstate(rs); np.random.set_state(ns)


    def rate(self, sinr):
        se = np.log2(1.0 + np.maximum(sinr, 0.0))
        if self.c.mcs_cap > 0: se = np.minimum(se, self.c.mcs_cap)
        return self.c.bw * se

    def dmax(self, power):
        return np.floor(self.rate(power * self.gain / self.noise) * self.c.tti / self.c.pkt_bits).astype(np.int64)

    def _traffic(self, i):
        c = self.c; s = self.tst[i]
        if s == 0:
            if random.random() < c.p01: s = 1
        else:
            if random.random() < c.p10: s = 0
        self.tst[i] = s
        h = max(1, int(np.random.poisson(self.burst[i]))) if s == 1 else 0
        l = int(np.random.poisson(self.lam[i]))
        return h, l

    def _enqueue(self, i, ph, pl, t):
        c = self.c
        sp = c.qmax - len(self.qh[i]); a = min(ph, sp); self.qh[i].extend([t] * a); dh = ph - a
        sp = c.qmax - len(self.ql[i]); a = min(pl, sp); self.ql[i].extend([t] * a); dl = pl - a
        self.gen_h[i] += ph; self.gen_l[i] += pl; self.drop_h[i] += dh; self.drop_l[i] += dl
        return dh, dl

    def _set_channel(self, gains):
        self.gain = gains
        self.sinr_h = self.c.p_high * gains / self.noise
        self.rate_h = self.rate(self.sinr_h)

    def _gains(self):
        return (self.dist ** -self.c.alpha) * np.random.exponential(scale=1.0, size=self.c.n)

    def _push_report(self):
        self.hist.append((np.array([len(q) for q in self.qh]), np.array([len(q) for q in self.ql])))
        qz = max(1, self.c.bsr_quant)
        h, l = self.hist[0]
        self.rep_h = (h // qz) * qz; self.rep_l = (l // qz) * qz


    def reset(self):
        c = self.c; n = c.n
        self.t = 0; self.prev_action = 0
        self.gen_h = np.zeros(n, np.int64); self.gen_l = np.zeros(n, np.int64)
        self.drop_h = np.zeros(n, np.int64); self.drop_l = np.zeros(n, np.int64)
        self.srv_h = np.zeros(n, np.int64); self.srv_l = np.zeros(n, np.int64)
        self.bits = np.zeros(n); self.dsum_h = 0.0; self.dsum_l = 0.0
        self.energy = 0.0; self.reward_sum = 0.0; self.low_slots = 0
        self.hist_avg = np.full(n, c.bw * 0.1); self.age = np.zeros(n, np.int64)
        self.served_hist = deque(maxlen=max(1, c.bsr_delay)); self.prev_sinr_db = None
        for i in range(n):
            self.qh[i].clear(); self.ql[i].clear(); self.tst[i] = 0
            ph, pl = self._traffic(i); self._enqueue(i, ph, pl, 0)
        if c.dist_mode == "uniform_area":
            self.dist = np.sqrt(np.random.uniform(c.dmin ** 2, c.dmax ** 2, n))
        else:
            self.dist = np.random.uniform(c.dmin, c.dmax, n)
        self._set_channel(self._gains())
        self.hist = deque(maxlen=c.bsr_delay + 1)
        self._push_report()
        return self.state()

    def step(self, a):
        c = self.c; n = c.n
        self.t += 1; self.prev_action = a
        u = a % n
        if len(self.levels) == 2:
            hi = (((a // n) % 2 == 1) or (c.power_lock == "high")) and c.power_lock != "low"
            P = c.p_high if hi else c.p_low
        else:
            P = c.p_high if c.power_lock == "high" else (c.p_low if c.power_lock == "low" else self.levels[a // n])
            hi = P >= c.p_high
        pre_h, pre_l = len(self.qh[u]), len(self.ql[u])
        self.energy += P * c.tti; self.low_slots += (not hi)
        cap = float(self.rate(P * self.gain[u] / self.noise)) * c.tti
        kmax = int(cap // c.pkt_bits)
        nh = min(pre_h, kmax); nl = min(pre_l, kmax - nh)
        for _ in range(nh): self.dsum_h += self.t - self.qh[u].popleft()
        for _ in range(nl): self.dsum_l += self.t - self.ql[u].popleft()
        self.srv_h[u] += nh; self.srv_l[u] += nl; self.bits[u] += (nh + nl) * c.pkt_bits
        self.served_hist.append((u, nh, nl))
        rescue = c.rescue_bonus if (c.rescue_bonus > 0 and nh + nl > 0 and self.age[u] >= c.rescue_thresh) else 0.0

        self.age += 1
        if nh + nl > 0: self.age[u] = 0

        thr = np.zeros(n); thr[u] = (nh + nl) * c.pkt_bits / c.tti
        self.hist_avg = 0.9 * self.hist_avg + 0.1 * thr

        aqm_drop = 0
        if c.aqm and (a // (2 * n)) % 2 == 1 and self.ql[u]:
            self.ql[u].popleft(); self.drop_l[u] += 1; aqm_drop = 1

        dc = dn = 0
        for i in range(n):
            ph, pl = self._traffic(i); a_, b_ = self._enqueue(i, ph, pl, self.t); dc += a_; dn += b_
        dn += aqm_drop

        W_H, W_L = c.w_high, c.w_low
        raw = W_H * nh + W_L * nl + rescue
        if c.loss_mode in ("loss", "both"): raw -= c.crit_pen * dc; raw -= c.norm_pen * dn
        if c.loss_mode in ("queue", "both"):
            wc, wn = ((c.crit_pen + c.norm_pen) / 2.0,) * 2 if c.q_equal else (c.crit_pen, c.norm_pen)
            raw -= c.q_scale * (wc * sum(len(q) for q in self.qh) + wn * sum(len(q) for q in self.ql)) / c.qmax
        if c.dpen > 0:
            raw -= c.dpen * c.crit_pen * sum(min(self.t - q[0], c.qmax) for q in self.qh if q) / c.qmax
        if c.power_mode == "v1":
            rc = sum(len(q) for q in self.qh) / max(1, n * c.qmax); rn = sum(len(q) for q in self.ql) / max(1, n * c.qmax)
            raw -= c.p_base * max(0.1, 1.0 - (0.8 * rc + 0.2 * rn))
        elif c.power_mode == "static":
            raw -= c.p_base
        elif c.power_mode == "price":
            raw -= c.lam_e * (P / c.p_high)
        raw -= float(np.sum(np.minimum(self.age, c.starve_max) ** 2.0)) * (0.5 * (4.0 / max(1, n))) * c.starve_scale
        if c.norm_mode == "raw": den = 1.0
        else: den = max(n * max(W_H, W_L) * 2.0, 50.0)
        r = raw / den
        self.reward_sum += r

        self._set_channel(self._gains()); self._push_report()
        return self.state(), float(r), self.t >= c.steps


    def state(self):
        c = self.c; n = c.n
        sdb = 10 * np.log10(np.maximum(self.sinr_h, 1e-12))
        sv = np.clip(sdb / self.norm_db, 0.0, 1.0)
        cols = [sv, self.rep_h / c.qmax, self.rep_l / c.qmax]
        if c.state_mode == "LIGHT_AGE":
            cols.append(np.minimum(self.age, c.starve_max) / c.starve_max)
        if c.state_mode in ("FULL", "EXTENDED"):
            hh = np.array([min(self.t - q[0], 100) if q else 0 for q in self.qh]) / 100.0
            hl = np.array([min(self.t - q[0], 100) if q else 0 for q in self.ql]) / 100.0
            cols += [hh, hl]
        if c.state_mode == "EXTENDED":
            prev = sdb if self.prev_sinr_db is None else self.prev_sinr_db
            trend = np.clip((sdb - prev + 5.0) / 10.0, 0, 1); self.prev_sinr_db = sdb
            tot = self.rep_h + self.rep_l
            dens = np.where(tot > 0, self.rep_h / np.maximum(tot, 1), 0.0)
            cols += [trend, dens]
        s = np.stack(cols, axis=1).reshape(-1)
        return np.concatenate([s, [self.prev_action / max(1, self.action_size - 1)]]).astype(np.float32)

    def idle_mask(self):
        return (self.rep_h + self.rep_l) == 0


    def metrics(self):
        c = self.c; T = c.steps * c.tti
        remain_h = np.array([len(q) for q in self.qh]).sum(); remain_l = np.array([len(q) for q in self.ql]).sum()
        gen_h = self.gen_h.sum(); gen_l = self.gen_l.sum()
        assert gen_h == self.srv_h.sum() + self.drop_h.sum() + remain_h
        sh, sl = self.srv_h.sum(), self.srv_l.sum()
        return dict(tput=self.bits.sum() / T / 1e6, cplr=100 * self.drop_h.sum() / max(1, gen_h),
                    nplr=100 * self.drop_l.sum() / max(1, gen_l), jain=jain(self.bits / T / 1e6),
                    energy=self.energy, low_pct=100 * self.low_slots / c.steps, reward=self.reward_sum,
                    c_delay=self.dsum_h / sh if sh else float("nan"), n_delay=self.dsum_l / sl if sl else float("nan"))


def make_policy(name, cfg: Cfg, **kw):
    L = max(2, cfg.n_power)
    if L == 2: return make_policy2(name, cfg, **kw)
    base = make_policy2(name, cfg, **kw); n = cfg.n
    def f(env):
        a = base(env)
        return (L - 1) * n + a % n if a >= n else (L - 2) * n + a
    return f


def make_policy2(name, cfg: Cfg, **kw):
    n = cfg.n; st = {"rr": 0}
    wh = kw.get("wh", cfg.w_high); a_ml = kw.get("a", 5.0)

    def pick_masked(score, env):
        s = np.where(env.idle_mask(), -np.inf, score)
        if np.all(np.isinf(s)): return 0
        return int(np.argmax(s))

    if name.endswith("_low"):
        base = make_policy2(name[:-4], cfg, **kw)
        return lambda env: base(env) % n

    def f(env: Env):
        rh, rl = env.rep_h, env.rep_l
        if name == "random":
            return random.randint(0, n - 1) + n
        if name == "rr":
            u = st["rr"]; st["rr"] = (u + 1) % n; return u + n
        if name == "maxsnr":
            return int(np.argmax(env.sinr_h)) + n
        if name == "rr_masked":
            for j in range(n):
                u = (st["rr"] + j) % n
                if not env.idle_mask()[u]: st["rr"] = (u + 1) % n; return u + n
            return st["rr"] + n
        if name == "maxsnr_masked":
            return pick_masked(env.sinr_h.copy(), env) + n
        if name == "wpf":
            w = np.where(rh > 0, wh, cfg.w_low)
            return pick_masked(w * env.rate_h / np.maximum(env.hist_avg, 1e-6), env) + n
        if name == "lcq":
            return pick_masked(rh * 1000.0 + rl, env) + n
        if name == "mw":
            q = np.where(rh > 0, rh.astype(float), 0.001 * rl)
            return pick_masked(q * env.rate_h, env) + n
        if name == "mlwdf":
            t = env.t
            hh = np.array([t - q[0] if q else 0 for q in env.qh]); hl = np.array([t - q[0] if q else 0 for q in env.ql])
            sc = np.maximum(a_ml * hh, hl) * env.rate_h / np.maximum(env.hist_avg, 1e-6)
            return pick_masked(sc, env) + n
        if name == "exppf":
            t = env.t
            hh = np.array([t - q[0] if q else 0 for q in env.qh]); hl = np.array([t - q[0] if q else 0 for q in env.ql])
            W = np.maximum(a_ml * hh, hl).astype(float); bl = ~env.idle_mask(); Wb = float(W[bl].mean()) if bl.any() else 0.0
            sc = np.exp(np.clip((W - Wb) / (1.0 + math.sqrt(Wb)), -50, 50)) * env.rate_h / np.maximum(env.hist_avg, 1e-6)
            return pick_masked(sc, env) + n
        if name in ("lcq_ga", "mw_ga"):
            sh = np.zeros(n); sl = np.zeros(n)
            for (u, nh, nl) in env.served_hist: sh[u] += nh; sl[u] += nl
            qh = np.maximum(rh - sh, 0.0); ql = np.maximum(rl - sl, 0.0)
            sc = qh * 1000.0 + ql if name == "lcq_ga" else np.where(qh > 0, qh, 0.001 * ql) * env.rate_h
            sc = np.where((qh + ql) == 0, -np.inf, sc)
            return (0 if np.all(np.isinf(sc)) else int(np.argmax(sc))) + n
        raise ValueError(name)
    return f


def run_episode(cfg, act_fn, seed):
    set_seed(seed); env = Env(cfg); s = env.reset()
    for _ in range(cfg.steps):
        s, _, _ = env.step(act_fn(env, s))
    return env.metrics()


def evaluate(cfg, act_fn_factory, seeds=TEST_SEEDS):
    rows = []
    for sd in seeds:
        rows.append(run_episode(cfg, act_fn_factory(), sd))
    out = {k: [r[k] for r in rows] for k in rows[0]}
    return out


def summarize(res):
    return {k: (float(np.nanmean(v)), float(ci95(v))) for k, v in res.items()}


def heuristic_factory(name, cfg, **kw):
    def fac():
        p = make_policy(name, cfg, **kw)
        return lambda env, s: p(env)
    return fac


class QNet:
    def __init__(self, din, dout, hid, dueling=False, rng=None):
        rng = rng or np.random.default_rng(0)
        def lin(i, o):
            k = 1.0 / math.sqrt(i)
            return rng.uniform(-k, k, (i, o)).astype(np.float32), rng.uniform(-k, k, (o,)).astype(np.float32)
        self.dueling = dueling
        W1, b1 = lin(din, hid); W2, b2 = lin(hid, hid)
        self.p = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
        if dueling:
            self.p["Wv"], self.p["bv"] = lin(hid, 1); self.p["Wa"], self.p["ba"] = lin(hid, dout)
        else:
            self.p["W3"], self.p["b3"] = lin(hid, dout)

    def forward(self, x, cache=False):
        p = self.p
        z1 = x @ p["W1"] + p["b1"]; h1 = np.maximum(z1, 0)
        z2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(z2, 0)
        if self.dueling:
            v = h2 @ p["Wv"] + p["bv"]; a = h2 @ p["Wa"] + p["ba"]
            q = v + a - a.mean(axis=1, keepdims=True)
        else:
            q = h2 @ p["W3"] + p["b3"]
        return (q, (x, h1, h2)) if cache else q

    def backward(self, dq, cache):
        x, h1, h2 = cache; p = self.p; g = {}
        if self.dueling:
            da = dq - dq.mean(axis=1, keepdims=True); dv = dq.sum(axis=1, keepdims=True)
            g["Wa"] = h2.T @ da; g["ba"] = da.sum(0); g["Wv"] = h2.T @ dv; g["bv"] = dv.sum(0)
            dh2 = da @ p["Wa"].T + dv @ p["Wv"].T
        else:
            g["W3"] = h2.T @ dq; g["b3"] = dq.sum(0); dh2 = dq @ p["W3"].T
        dz2 = dh2 * (h2 > 0); g["W2"] = h1.T @ dz2; g["b2"] = dz2.sum(0)
        dz1 = (dz2 @ p["W2"].T) * (h1 > 0); g["W1"] = x.T @ dz1; g["b1"] = dz1.sum(0)
        return g

    def copy_from(self, o):
        for k in self.p: self.p[k][...] = o.p[k]


class SharedQNet:
    def __init__(self, n, k, hid, rng=None, L=2):
        rng = rng or np.random.default_rng(0)
        def lin(i, o):
            kk = 1.0 / math.sqrt(i)
            return rng.uniform(-kk, kk, (i, o)).astype(np.float32), rng.uniform(-kk, kk, (o,)).astype(np.float32)
        self.n, self.k, self.dueling = n, k, False
        W1, b1 = lin(k + 2, hid); W2, b2 = lin(hid, hid); W3, b3 = lin(hid, L)
        self.p = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}

    def _local(self, x):
        B = x.shape[0]; n, k = self.n, self.k
        f = x[:, :n * k].reshape(B, n, k)
        L = self.p["W3"].shape[1]
        a = np.rint(x[:, -1] * (L * n - 1)).astype(np.int64)
        chosen = (np.arange(n)[None, :] == (a % n)[:, None]).astype(np.float32)
        high = chosen * ((a // n) / (L - 1))[:, None].astype(np.float32)
        return np.concatenate([f, chosen[:, :, None], high[:, :, None]], axis=2).reshape(B * n, k + 2)

    def forward(self, x, cache=False):
        p = self.p; B = x.shape[0]; n = self.n
        X = self._local(x)
        h1 = np.maximum(X @ p["W1"] + p["b1"], 0); h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
        L = p["W3"].shape[1]; o = (h2 @ p["W3"] + p["b3"]).reshape(B, n, L)
        q = np.concatenate([o[:, :, j] for j in range(L)], axis=1)
        return (q, (X, h1, h2, B)) if cache else q

    def backward(self, dq, cache):
        X, h1, h2, B = cache; p = self.p; n = self.n; g = {}
        L = p["W3"].shape[1]; do = np.stack([dq[:, j * n:(j + 1) * n] for j in range(L)], axis=2).reshape(B * n, L)
        g["W3"] = h2.T @ do; g["b3"] = do.sum(0); dz2 = (do @ p["W3"].T) * (h2 > 0)
        g["W2"] = h1.T @ dz2; g["b2"] = dz2.sum(0); dz1 = (dz2 @ p["W2"].T) * (h1 > 0)
        g["W1"] = X.T @ dz1; g["b1"] = dz1.sum(0)
        return g

    def copy_from(self, o):
        for kk in self.p: self.p[kk][...] = o.p[kk]


class Adam:
    def __init__(self, params, lr=1e-3):
        self.lr = lr; self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}; self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads, max_norm=1.0):
        norm = math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))
        sc = min(1.0, max_norm / (norm + 1e-6)); self.t += 1
        b1, b2 = 0.9, 0.999; c1 = 1 - b1 ** self.t; c2 = 1 - b2 ** self.t
        for k in params:
            g = grads[k] * sc
            self.m[k] = b1 * self.m[k] + (1 - b1) * g; self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            params[k] -= (self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + 1e-8)).astype(np.float32)


def hidden_size(sdim, hmax=512, fixed=0):
    return fixed if fixed > 0 else min(4 * sdim, hmax)




def greedy_factory(qnet, cfg):
    n = cfg.n
    def fac():
        def act(env, s):
            q = qnet.forward(s[None, :].astype(np.float32))[0]
            if cfg.mask_idle_actions:
                m = np.tile(env.idle_mask(), env.action_size // env.c.n)
                if not m.all(): q = np.where(m, -1e9, q)
            return int(np.argmax(q))
        return act
    return fac


def train_dqn(cfg: Cfg, seed=1, episodes=1000, double=False, dueling=False, hidden_fixed=0, hmax=512,
              lr=1e-3, gamma=0.99, batch=64, mem=10000, eps_decay=100000, eps_start=1.0, eps_end=0.05, target_every=10,
              val_every=50, patience_checks=0, log=print, init_qnet=None, ckpt_path=None, ckpt_every=0, shared_hidden=0):
    set_seed(seed); rng = np.random.default_rng(seed)
    env = Env(cfg); sdim, adim = env.state_dim, env.action_size
    hid = hidden_size(sdim, hmax, hidden_fixed)
    if shared_hidden > 0:
        hid = shared_hidden; kfe = (sdim - 1) // cfg.n
        L_ = max(2, cfg.n_power); net = init_qnet or SharedQNet(cfg.n, kfe, hid, rng, L_); tgt = SharedQNet(cfg.n, kfe, hid, rng, L_); tgt.copy_from(net)
    else:
        net = init_qnet or QNet(sdim, adim, hid, dueling, rng); tgt = QNet(sdim, adim, hid, net.dueling, rng); tgt.copy_from(net)
    opt = Adam(net.p, lr)
    S = np.zeros((mem, sdim), np.float32); A = np.zeros(mem, np.int64); R = np.zeros(mem, np.float32)
    S2 = np.zeros((mem, sdim), np.float32); Dn = np.zeros(mem, np.float32); ptr = 0; size = 0
    gstep = 0; curve = []; vlog = []; best = (-1e18, None, 0); bad = 0; t0 = time.time(); start_ep = 1; prev_wall = 0.0
    fp = dict(cfg=asdict(cfg), seed=seed, episodes=episodes, double=double, dueling=dueling, hid=hid, lr=lr, gamma=gamma,
              batch=batch, mem=mem, eps_decay=eps_decay, eps_start=eps_start, eps_end=eps_end, target_every=target_every,
              val_every=val_every, patience_checks=patience_checks, init=init_qnet is not None)
    if shared_hidden > 0: fp["shared_hidden"] = shared_hidden
    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as fh: ck = pickle.load(fh)
        if ck["fp"] != fp: raise RuntimeError(f"checkpoint {ckpt_path} was made with other settings; not resuming")
        net.p = ck["net"]; tgt.p = ck["tgt"]; opt.t, opt.m, opt.v = ck["opt"]
        S, A, R, S2, Dn, ptr, size = ck["mem"]; gstep, curve, vlog, best, bad = ck["cnt"]; env = ck["env"]
        random.setstate(ck["rs_py"]); np.random.set_state(ck["rs_np"]); rng.bit_generator.state = ck["rs_gen"]
        start_ep = ck["ep"] + 1; prev_wall = ck["wall"]; t0 = time.time() - prev_wall
        log(f"  resumed from {ckpt_path} after episode {ck['ep']}")
    for ep in range(start_ep, episodes + 1):
        s = env.reset(); ep_r = 0.0
        for _ in range(cfg.steps):
            gstep += 1
            eps = eps_end + (eps_start - eps_end) * math.exp(-gstep / eps_decay)
            if random.random() < eps: a = random.randint(0, adim - 1)
            else:
                q = net.forward(s[None, :])[0]
                if cfg.mask_idle_actions:
                    m = np.tile(env.idle_mask(), env.action_size // env.c.n)
                    if not m.all(): q = np.where(m, -1e9, q)
                a = int(np.argmax(q))
            s2, r, done = env.step(a)
            S[ptr] = s; A[ptr] = a; R[ptr] = r; S2[ptr] = s2; Dn[ptr] = float(done); ptr = (ptr + 1) % mem; size = min(size + 1, mem)
            s = s2; ep_r += r
            if size >= batch:
                idx = rng.integers(0, size, batch)
                q, cache = net.forward(S[idx], cache=True)
                with_t = tgt.forward(S2[idx])
                if double:
                    a2 = np.argmax(net.forward(S2[idx]), axis=1); nxt = with_t[np.arange(batch), a2]
                else:
                    nxt = with_t.max(axis=1)
                y = R[idx] + gamma * nxt * (1 - Dn[idx])
                qa = q[np.arange(batch), A[idx]]
                diff = qa - y
                dq = np.zeros_like(q); dq[np.arange(batch), A[idx]] = np.clip(diff, -1.0, 1.0) / batch
                opt.step(net.p, net.backward(dq, cache))
        if ep % target_every == 0: tgt.copy_from(net)
        curve.append(ep_r)
        if ep % val_every == 0 or ep == episodes:
            fac = greedy_factory(net, cfg)
            vr = float(np.mean([run_episode(cfg, fac(), sd)["reward"] for sd in VAL_SEEDS]))
            vlog.append((ep, vr))
            if vr > best[0]: best = (vr, {k: v.copy() for k, v in net.p.items()}, ep); bad = 0
            else: bad += 1
            log(f"  ep {ep:5d}  train-R(last{val_every}) {np.mean(curve[-val_every:]):8.2f}  val-R {vr:8.2f}  best@{best[2]}  eps {eps:.3f}  {time.time()-t0:6.0f}s")
            if patience_checks and bad >= patience_checks: log("  early stop (validation)"); break
        if ckpt_path and ckpt_every and ep % ckpt_every == 0 and ep < episodes:
            ck = dict(fp=fp, ep=ep, net=net.p, tgt=tgt.p, opt=(opt.t, opt.m, opt.v), mem=(S, A, R, S2, Dn, ptr, size),
                      cnt=(gstep, curve, vlog, best, bad), env=env, rs_py=random.getstate(), rs_np=np.random.get_state(),
                      rs_gen=rng.bit_generator.state, wall=time.time() - t0)
            with open(ckpt_path + ".tmp", "wb") as fh: pickle.dump(ck, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(ckpt_path + ".tmp", ckpt_path)
    net.p = best[1]
    return net, dict(curve=curve, val=vlog, best_ep=best[2], wall=time.time() - t0, hidden=hid, sdim=sdim, adim=adim,
                     **({"qnet": "shared_per_user", "shared_hidden": shared_hidden} if shared_hidden > 0 else {}))


def fmt(res, keys=("tput", "cplr", "nplr", "jain", "energy", "low_pct", "c_delay", "n_delay")):
    s = summarize(res)
    return "  ".join(f"{k} {s[k][0]:.3f}±{s[k][1]:.3f}" if k in ("energy",) else f"{k} {s[k][0]:.2f}±{s[k][1]:.2f}" for k in keys)


HEUR = {"random": {}, "rr": {}, "maxsnr": {}, "wpf": {}, "lcq": {}, "mw": {}, "mlwdf": {"a": 1.0}, "exppf": {"a": 20.0}}


def cmd_baselines(a):
    cfg = cfg_from_kv(a.set); cfg.n = a.n
    names = a.policies.split(",") if a.policies else list(HEUR)
    os.makedirs(a.out, exist_ok=True); rows = []
    for nm in names:
        kw = dict(HEUR.get(nm.split(":")[0], {}))
        if ":" in nm:
            for kv in nm.split(":")[1:]:
                k, v = kv.split("="); kw[k] = float(v)
        base = nm.split(":")[0]
        res = evaluate(cfg, heuristic_factory(base, cfg, **kw))
        print(f"N={cfg.n:2d} {nm:18s} {fmt(res)}", flush=True)
        sm = summarize(res); rows.append([cfg.n, nm] + [round(x, 5) for k in ("tput", "cplr", "nplr", "jain", "energy", "low_pct") for x in sm[k]])
    with open(os.path.join(a.out, f"baselines_N{cfg.n}_{a.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["N", "policy", "tput", "tput_ci", "cplr", "cplr_ci", "nplr", "nplr_ci", "jain", "jain_ci", "energy", "energy_ci", "low_pct", "low_pct_ci"]); w.writerows(rows)


def cmd_train(a):
    cfg = cfg_from_kv(a.set); cfg.n = a.n
    name = f"{a.name}_N{cfg.n}_s{a.seed}"; os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, name + ".json")
    if os.path.exists(path) and not a.force: print("skip (done):", name); return
    print(f"== train {name}  cfg: {a.set}  double={a.double} dueling={a.dueling} episodes={a.episodes}", flush=True)
    net, info = train_dqn(cfg, seed=a.seed, episodes=a.episodes, double=a.double, dueling=a.dueling, hidden_fixed=a.hidden,
                          eps_decay=a.eps_decay, mem=a.mem, gamma=a.gamma, lr=a.lr, eps_start=a.eps_start, val_every=a.val_every, patience_checks=a.patience,
                          ckpt_path=os.path.join(a.out, name + "_ckpt.pkl") if a.ckpt_every else None, ckpt_every=a.ckpt_every,
                          shared_hidden=getattr(a, "shared_hidden", 0))
    res = evaluate(cfg, greedy_factory(net, cfg))
    print("  TEST  " + fmt(res), flush=True)
    np.savez(os.path.join(a.out, name + "_weights.npz"), **net.p)
    json.dump(dict(name=a.name, n=cfg.n, seed=a.seed, cfg=asdict(cfg), args=vars(a), test=res, info=info), open(path, "w"))
    ck = os.path.join(a.out, name + "_ckpt.pkl")
    if os.path.exists(ck): os.remove(ck)




def load_model(json_path):
    d = json.load(open(json_path))
    F = {f.name for f in fields(Cfg)}
    cfg = Cfg(**{k: v for k, v in d["cfg"].items() if k in F})
    w = np.load(json_path[:-5] + "_weights.npz"); info = d["info"]
    if "shared_hidden" in info:
        q = SharedQNet(cfg.n, (info["sdim"] - 1) // cfg.n, info["shared_hidden"], L=w["W3"].shape[1])
    else:
        q = QNet(info["sdim"], info["adim"], info["hidden"], bool(d["args"].get("dueling", False)))
    q.p = {k: w[k] for k in w.files}
    return d, cfg, q


def policy_factory(q, cfg, low=False, masked=False):
    n = cfg.n
    def fac():
        def act(env, s):
            v = q.forward(s[None, :].astype(np.float32))[0]
            if masked or cfg.mask_idle_actions:
                m = np.tile(env.idle_mask(), env.action_size // n)
                if not m.all(): v = np.where(m, -1e9, v)
            a = int(np.argmax(v))
            if low:
                L = len(env.levels)
                a = a % n + (L - 2) * n if L > 2 else a % n
            return a
        return act
    return fac


def run_episode_gaps(cfg, act_fn, seed, long_wait=50, starved_wait=100):
    set_seed(seed); env = Env(cfg); s = env.reset(); n = cfg.n
    gap = np.zeros(n, int); maxgap = np.zeros(n, int); long_slots = np.zeros(n, int); backlogged = 0
    for _ in range(cfg.steps):
        qh = np.array([len(x) for x in env.qh]); ql = np.array([len(x) for x in env.ql])
        bk = (qh + ql) > 0; before = env.srv_h + env.srv_l
        a = act_fn(env, s); s, _, _ = env.step(a); u = a % n
        served = np.zeros(n, bool); served[u] = (env.srv_h + env.srv_l)[u] > before[u]
        backlogged += int(bk.sum())
        for i in range(n):
            if bk[i] and not served[i]:
                gap[i] += 1
                if gap[i] == long_wait: long_slots[i] += long_wait
                elif gap[i] > long_wait: long_slots[i] += 1
            else:
                maxgap[i] = max(maxgap[i], gap[i]); gap[i] = 0
    maxgap = np.maximum(maxgap, gap)
    m = env.metrics(); ut = env.bits / (cfg.steps * cfg.tti) / 1e6
    m.update(starved_share=100 * long_slots.sum() / max(1, backlogged), users_starved=int((maxgap >= starved_wait).sum()),
             min_mean_tput=float(ut.min() / max(ut.mean(), 1e-9)))
    return m


def cmd_evaluate(a):
    for path in a.runs:
        d, cfg, q = load_model(path)
        fac = policy_factory(q, cfg, a.low, a.masked)
        if a.gaps:
            rows = [run_episode_gaps(cfg, fac(), sd) for sd in TEST_SEEDS]
            res = {k: [r[k] for r in rows] for k in rows[0]}
        else:
            res = evaluate(cfg, fac)
        same = "" if (a.low or a.masked) else ("  matches stored result" if all(
            np.allclose(np.array(res[k], float), np.array(d["test"][k], float), rtol=1e-9, atol=1e-12, equal_nan=True)
            for k in d["test"] if k in res) else "  DIFFERS from stored result")
        keys = ("tput", "cplr", "nplr", "jain", "energy", "low_pct") + (("starved_share", "users_starved") if a.gaps else ())
        print(f"{os.path.basename(path)}  " + "  ".join(f"{k} {np.nanmean(res[k]):.4f}" for k in keys) + same, flush=True)


def cmd_aggregate(a):
    runs = {}
    for f in glob.glob(os.path.join(a.out, "*.json")):
        d = json.load(open(f)); runs.setdefault((d["name"], d["n"]), []).append(d)
    rows = []
    print(f"{'config':28s} {'seeds':>5s}  " + "  ".join(f"{k:>16s}" for k in ("tput", "cplr", "nplr", "jain", "energy")))
    for (nm, n), ds in sorted(runs.items()):
        per = {k: [float(np.nanmean(d["test"][k])) for d in ds] for k in ("tput", "cplr", "nplr", "jain", "energy", "low_pct")}
        cells = [f"{np.mean(per[k]):7.2f}±{ci95(per[k]):5.2f}" for k in ("tput", "cplr", "nplr", "jain")] + [f"{np.mean(per['energy']):7.4f}±{ci95(per['energy']):.4f}"]
        print(f"{nm+' N='+str(n):28s} {len(ds):5d}  " + "  ".join(f"{c:>16s}" for c in cells))
        rows.append([nm, n, len(ds)] + [round(x, 5) for k in ("tput", "cplr", "nplr", "jain", "energy", "low_pct") for x in (np.mean(per[k]), ci95(per[k]))])
    with open(os.path.join(a.out, "aggregate.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["config", "N", "train_seeds", "tput", "tput_ci", "cplr", "cplr_ci", "nplr", "nplr_ci", "jain", "jain_ci", "energy", "energy_ci", "low_pct", "low_pct_ci"]); w.writerows(rows)




def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--n", type=int, default=16); p.add_argument("--set", nargs="*", default=[]); p.add_argument("--out", default="results")
    p = sp.add_parser("baselines"); common(p); p.add_argument("--policies", default=""); p.add_argument("--tag", default="rules")
    p = sp.add_parser("train"); common(p); p.add_argument("--name", required=True); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--episodes", type=int, default=1000); p.add_argument("--double", action="store_true"); p.add_argument("--dueling", action="store_true")
    p.add_argument("--hidden", type=int, default=0); p.add_argument("--eps_decay", type=float, default=50000); p.add_argument("--mem", type=int, default=10000)
    p.add_argument("--gamma", type=float, default=0.9); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--val_every", type=int, default=50); p.add_argument("--patience", type=int, default=0); p.add_argument("--force", action="store_true")
    p.add_argument("--ckpt_every", type=int, default=25)
    p.add_argument("--shared_hidden", type=int, default=0)
    p = sp.add_parser("aggregate"); common(p)
    p = sp.add_parser("evaluate"); p.add_argument("runs", nargs="+")
    p.add_argument("--low", action="store_true"); p.add_argument("--masked", action="store_true"); p.add_argument("--gaps", action="store_true")
    a = ap.parse_args()
    {"baselines": cmd_baselines, "train": cmd_train, "evaluate": cmd_evaluate, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()
