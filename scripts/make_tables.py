"""Builds every table of the paper and of the Supporting Information from the files in results/ and writes TABLES.md.

DQN rows: mean over the ten trained models of each model's mean over the 20 test episodes, with a 95% t-interval.
Rule rows: mean over the 20 test episodes, with a 95% t-interval.
Requires results/rules (scripts/run_rules.py) and results/derived (scripts/evaluate_models.py).
"""
import glob, json, os
import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results")
KEYS = ["tput", "cplr", "nplr", "c_delay", "n_delay", "jain", "energy"]
DIG = {"tput": 2, "cplr": 2, "nplr": 2, "c_delay": 1, "n_delay": 1, "jain": 3, "energy": 4, "low_pct": 1, "starved_share": 2}
HEAD = {"tput": "Throughput (Mbps)", "cplr": "C-PLR (%)", "nplr": "N-PLR (%)", "c_delay": "Critical delay (slots)",
        "n_delay": "Routine delay (slots)", "jain": "Jain", "energy": "Energy (J/episode)", "low_pct": "P_low share (%)",
        "starved_share": "Starved share (%)"}


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def seeds(name, n, key):
    out = []
    for f in sorted(glob.glob(f"{R}/dqn/{name}/{name}_N{n}_s*.json")):
        out.append(float(np.nanmean(json.load(open(f))["test"][key])))
    assert out, (name, n)
    return out


def derived_seeds(name, n, variant, key):
    d = json.load(open(f"{R}/derived/{name}.json"))["models"]
    return [m[variant][key] for k, m in sorted(d.items()) if k.startswith(f"N{n}_")]


GAP = ("starved_share", "users_starved", "min_mean_tput")


def dqn(name, n, key, variant=None):
    if variant == "plain" and key not in GAP:
        variant = None
    return ci(derived_seeds(name, n, variant, key) if variant else seeds(name, n, key))


_rules = {}
def rule(setting, key, metric):
    if setting not in _rules: _rules[setting] = json.load(open(f"{R}/rules/{setting}.json"))
    return tuple(_rules[setting]["rules"][key]["summary"][metric])


def nu(setting, r):
    if setting not in _rules: _rules[setting] = json.load(open(f"{R}/rules/{setting}.json"))
    return _rules[setting]["selected_nu"][r]


def fmt(v, key):
    m, h = v; d = DIG.get(key, 2)
    return f"{m:.{d}f} ± {h:.{d}f}"


def welch(a, b): return stats.ttest_ind(a, b, equal_var=False).pvalue


def table(title, cols, rows, note=""):
    s = [f"\n## {title}\n", "| | " + " | ".join(HEAD.get(c, c) for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for label, cells in rows:
        s.append(f"| {label} | " + " | ".join(cells) + " |")
    if note: s.append(f"\n{note}")
    return "\n".join(s)


def dqn_row(label, name, n, cols, variant=None):
    return (label, [fmt(dqn(name, n, c, variant), c) for c in cols])


def rule_row(label, setting, key, cols):
    return (label, [fmt(rule(setting, key, c), c) for c in cols])


out = ["# Tables of the paper and the Supporting Information, rebuilt from results/"]

# Table II
A = "A16_0.9"; m_nu, e_nu = nu(A, "mlwdf"), nu(A, "exppf")
rows = [dqn_row("DQN (proposed)", "dqn_proposed", 16, KEYS), dqn_row("Shared DQN", "shared", 16, KEYS),
        rule_row("Max-Weight", A, "mw", KEYS), rule_row("LCQ", A, "lcq", KEYS),
        rule_row(f"M-LWDF (nu = {m_nu:g})", A, f"mlwdf_nu{m_nu:g}", KEYS), rule_row(f"EXP/PF (nu = {e_nu:g})", A, f"exppf_nu{e_nu:g}", KEYS),
        rule_row("W-PF", A, "wpf", KEYS), rule_row("Round Robin", A, "rr", KEYS), rule_row("Random", A, "random", KEYS),
        rule_row("Max-SNR", A, "maxsnr", KEYS),
        dqn_row("DQN (proposed), run at P_low", "dqn_proposed", 16, KEYS, "low"),
        dqn_row("DQN trained and run at P_low", "dqn_trained_at_plow", 16, KEYS),
        dqn_row("Shared DQN, run at P_low", "shared", 16, KEYS, "low"),
        rule_row("Max-Weight at P_low", A, "mw_low", KEYS), rule_row("LCQ at P_low", A, "lcq_low", KEYS),
        rule_row(f"M-LWDF (nu = {m_nu:g}) at P_low", A, f"mlwdf_nu{m_nu:g}_low", KEYS),
        rule_row(f"EXP/PF (nu = {e_nu:g}) at P_low", A, f"exppf_nu{e_nu:g}_low", KEYS), rule_row("W-PF at P_low", A, "wpf_low", KEYS)]
p_vs = {k: stats.ttest_1samp(seeds("dqn_proposed", 16, "cplr"), rule(A, k, "cplr")[0]).pvalue
        for k in ("mw", "lcq", f"mlwdf_nu{m_nu:g}", f"exppf_nu{e_nu:g}", "wpf")}
masked = [dqn_row("DQN, users with empty queues excluded", "dqn_proposed", 16, KEYS, "masked"),
          dqn_row("Shared DQN, users with empty queues excluded", "shared", 16, KEYS, "masked"),
          rule_row("Round Robin, users with empty queues excluded", A, "rr_masked", KEYS),
          rule_row("Max-SNR, users with empty queues excluded", A, "maxsnr_masked", KEYS)]
out.append(table("Table II. Overall performance at heavy congestion (N = 16, Load = 0.9)", KEYS, rows,
                 "One-sample t-test of the ten DQN critical losses against each rule: " + ", ".join(f"{k} p = {v:.2g}" for k, v in p_vs.items())))
prim = seeds("dqn_proposed", 16, "cplr")
out.append(f"\nDQN (proposed), C-PLR of the ten trained models: mean {np.mean(prim):.2f}%, median {np.median(prim):.2f}%, "
           f"range {min(prim):.2f}-{max(prim):.2f}%.")
out.append(table("Section VI-A. Same exclusion of users with empty queues", KEYS, masked))

# Table III
cols = ["tput", "cplr", "nplr", "jain", "energy", "low_pct"]
rows = [dqn_row(f"DQN, zeta = {z}", f"dqn_price_{z}", 16, cols) for z in (50, 100)] + \
       [dqn_row("DQN, zeta = 200 (second set of ten seeds)", "dqn_proposed_second_set", 16, cols)] + \
       [dqn_row(f"DQN, zeta = {z}", f"dqn_price_{z}", 16, cols) for z in (400, 500)] + \
       [dqn_row("Shared DQN, two power levels", "shared", 16, cols),
        ("Shared DQN, six power levels", [fmt(dqn("shared_6levels", 16, c), c) for c in cols[:-1]] + ["- (not defined for six levels)"])]
prices = {50: "dqn_price_50", 100: "dqn_price_100", 200: "dqn_proposed_second_set", 400: "dqn_price_400", 500: "dqn_price_500"}
z = [p for p in prices for _ in range(10)]
en = sum((seeds(v, 16, "energy") for v in prices.values()), []); cl = sum((seeds(v, 16, "cplr") for v in prices.values()), [])
note = (f"Spearman over the fifty models: energy rho = {stats.spearmanr(z, en)[0]:.2f}; critical loss rho = {stats.spearmanr(z, cl)[0]:.2f} "
        f"(p = {stats.spearmanr(z, cl)[1]:.1g}). First vs second set at zeta = 200: Welch p = "
        f"{welch(seeds('dqn_proposed', 16, 'cplr'), seeds('dqn_proposed_second_set', 16, 'cplr')):.2f}. Six vs two levels (shared): energy p = "
        f"{welch(seeds('shared_6levels', 16, 'energy'), seeds('shared', 16, 'energy')):.3f}, critical loss p = "
        f"{welch(seeds('shared_6levels', 16, 'cplr'), seeds('shared', 16, 'cplr')):.2f}.")
out.append(table("Table III. Energy price (N = 16, Load = 0.9)", cols, rows, note))

# Table IV
cols = ["cplr", "nplr", "tput", "jain", "c_delay", "energy", "low_pct"]
rows = [dqn_row("Reference (occupancy penalty, beta = 0.99)", "ref_design", 16, cols),
        dqn_row("Single drop penalty for both classes", "ref_single_drop_penalty", 16, cols),
        dqn_row("+ Rescue bonus for starved users", "ref_rescue_bonus", 16, cols),
        dqn_row("+ AQM (4N actions)", "ref_aqm", 16, cols),
        dqn_row("RAW reward, N = 32", "ref_raw_reward", 32, cols), dqn_row("Normalised reward, N = 32", "ref_normalised", 32, cols),
        dqn_row("Occupancy penalty scaled by 0.1", "ref_occupancy_x0.1", 16, cols),
        dqn_row("Constant penalty of 5 in every slot", "ref_constant_penalty", 16, cols)]
ref = seeds("ref_design", 16, "cplr")
note = "Welch p against the reference: " + ", ".join(f"{k} {welch(seeds(k, 16, 'cplr'), ref):.2g}" for k in
       ("ref_single_drop_penalty", "ref_rescue_bonus", "ref_aqm", "ref_occupancy_x0.1", "ref_constant_penalty"))
note += f"; critical delay with AQM p = {welch(seeds('ref_aqm', 16, 'c_delay'), seeds('ref_design', 16, 'c_delay')):.3f}"
out.append(table("Table IV. Reward ablation of the reference design", cols, rows, note))

# Section VI-B.1: occupancy penalty instead of drop penalties
cols = ["cplr", "nplr"]
rows = [dqn_row(lab, k, 16, cols) for lab, k in (("Queue-occupancy penalty", "queue_penalty"), ("Queue-occupancy penalty x4", "queue_penalty_x4"),
        ("Queue-occupancy penalty, one weight", "queue_penalty_one_weight"), ("Drop penalties (proposed)", "dqn_proposed"))]
note = "Welch p against the proposed: " + ", ".join(f"{k} {welch(seeds(k, 16, 'cplr'), seeds('dqn_proposed', 16, 'cplr')):.1g}"
                                              for k in ("queue_penalty", "queue_penalty_x4", "queue_penalty_one_weight"))
out.append(table("Section VI-B.1. Drop penalty versus queue-occupancy penalty", cols, rows, note))

# Table V
cols = ["cplr", "starved_share", "jain"]
def dqn_gap_row(label, name, n=16):
    return (label, [fmt(dqn(name, n, c, "plain"), c) for c in cols])
rows = [dqn_gap_row(f"DQN, omega_s = {w}", k) for w, k in (("0", "starvation_0"), ("0.25", "starvation_0.25"),
        ("1 (proposed)", "dqn_proposed"), ("4", "starvation_4"))] + \
       [rule_row(l, A, k, cols) for l, k in (("Max-Weight", "mw"), ("LCQ", "lcq"), (f"M-LWDF (nu = {m_nu:g})", f"mlwdf_nu{m_nu:g}"),
        (f"EXP/PF (nu = {e_nu:g})", f"exppf_nu{e_nu:g}"), ("W-PF", "wpf"))]
out.append(table("Table V. Starvation weight and the loss-fairness trade-off (N = 16, Load = 0.9)", cols, rows))

# Table VI
cols = ["cplr", "starved_share", "jain", "energy"]
prop = seeds("dqn_proposed", 16, "cplr"); rows = []
for lab, k in (("Proposed", "dqn_proposed"), ("kappa_c/W_high = 2.5", "kcrit_2.5"), ("kappa_c/W_high = 10", "kcrit_10"),
               ("kappa_n/W_low = 1", "knorm_1"), ("kappa_n/W_low = 4", "knorm_4"), ("beta = 0.5", "beta_0.5"), ("beta = 0.99", "beta_0.99")):
    p = "-" if k == "dqn_proposed" else f"p = {welch(seeds(k, 16, 'cplr'), prop):.2f}"
    rows.append((f"{lab} ({p})", [fmt(dqn(k, 16, c, "plain"), c) for c in cols]))
out.append(table("Table VI. Sensitivity of the reward values (N = 16, Load = 0.9)", cols, rows, "p: Welch test of C-PLR against the proposed configuration."))

# W_high choice (Section IV-B)
cols = ["cplr", "jain", "energy"]
rows = [dqn_row("W_high = 5, N = 16", "whigh_5", 16, cols), dqn_row("W_high = 10, N = 16", "whigh_10", 16, cols),
        dqn_row("W_high = 20, N = 16 (proposed)", "dqn_proposed", 16, cols), dqn_row("W_high = 5, N = 4 (proposed)", "dqn_proposed", 4, cols),
        dqn_row("W_high = 20, N = 4", "whigh_20", 4, cols), dqn_row("W_high = 20, N = 32 (proposed)", "dqn_proposed", 32, cols),
        dqn_row("W_high = 40, N = 32", "whigh_40", 32, cols)]
note = (f"Welch p: W_high 5 vs 20 at N = 16: {welch(seeds('whigh_5', 16, 'cplr'), prop):.2f}; "
        f"W_high 40 vs 20 at N = 32: {welch(seeds('whigh_40', 32, 'cplr'), seeds('dqn_proposed', 32, 'cplr')):.2f}")
out.append(table("Section IV-B. Choice of W_high", cols, rows, note))

# Table VII
cols = ["tput", "cplr", "jain"]
rows = [dqn_row(f"N = {n}, {s.split('_')[1].upper()}", s, n, cols) for n in (4, 16, 32)
        for s in ("state_light_h256", "state_full_h256", "state_extended_h256")]
note = "Welch p of C-PLR, LIGHT against FULL / EXTENDED: " + "; ".join(
    f"N = {n}: {welch(seeds('state_light_h256', n, 'cplr'), seeds('state_full_h256', n, 'cplr')):.2g} / "
    f"{welch(seeds('state_light_h256', n, 'cplr'), seeds('state_extended_h256', n, 'cplr')):.2g}" for n in (16, 32))
out.append(table("Table VII. State representation across densities (Load = 0.9, hidden-layer size 256)", cols, rows, note))

# Section VI-D: service age
cols = ["cplr"]
rows = [dqn_row("LIGHT+AGE, idealised", "dqn_light_age", 16, cols)]
for L in ("0.35", "0.5", "0.7", "0.9"):
    rows += [dqn_row(f"Capped, Load {L}, LIGHT", f"capped_light_L{L}", 16, cols), dqn_row(f"Capped, Load {L}, LIGHT+AGE", f"capped_light_age_L{L}", 16, cols)]
rows += [dqn_row("Capped, Load 0.5, FULL", "capped_full_L0.5", 16, cols), dqn_row("Capped, Load 0.5, EXTENDED", "capped_extended_L0.5", 16, cols)]
note = f"LIGHT+AGE vs LIGHT, idealised: p = {welch(seeds('dqn_light_age', 16, 'cplr'), prop):.2f}; capped: " + ", ".join(
    f"Load {L} p = {welch(seeds(f'capped_light_age_L{L}', 16, 'cplr'), seeds(f'capped_light_L{L}', 16, 'cplr')):.1g}" for L in ("0.35", "0.5", "0.7", "0.9"))
out.append(table("Section VI-D. Time since last service", cols, rows, note))

# Table VIII and Table S6
cols = ["cplr", "tput", "jain"]; rows = []; s6 = []
for n in (4, 16, 20, 24, 28, 32):
    s = f"A{n}_0.9"; en, mn = nu(s, "exppf"), nu(s, "mlwdf")
    rows += [dqn_row(f"N = {n}, DQN (proposed)", "dqn_proposed", n, cols), dqn_row(f"N = {n}, Shared DQN", "shared", n, cols),
             rule_row(f"N = {n}, Max-Weight", s, "mw", cols), rule_row(f"N = {n}, LCQ", s, "lcq", cols),
             rule_row(f"N = {n}, EXP/PF (nu = {en:g})", s, f"exppf_nu{en:g}", cols), rule_row(f"N = {n}, W-PF", s, "wpf", cols)]
    s6 += [rule_row(f"N = {n}, M-LWDF (nu = {mn:g})", s, f"mlwdf_nu{mn:g}", cols)]
notes = []
for n in (16, 20, 24, 28, 32):
    s = f"A{n}_0.9"; en = nu(s, "exppf")
    notes.append(f"N = {n}: shared vs DQN p = {welch(seeds('shared', n, 'cplr'), seeds('dqn_proposed', n, 'cplr')):.2g}; "
                 f"DQN vs EXP/PF p = {stats.ttest_1samp(seeds('dqn_proposed', n, 'cplr'), rule(s, f'exppf_nu{en:g}', 'cplr')[0]).pvalue:.2g}; "
                 f"shared vs EXP/PF p = {stats.ttest_1samp(seeds('shared', n, 'cplr'), rule(s, f'exppf_nu{en:g}', 'cplr')[0]).pvalue:.2g}")
out.append(table("Table VIII. Schedulers across user densities (Load = 0.9)", cols, rows, "\n".join(notes)))
cols32 = ["starved_share", "users_starved", "min_mean_tput"]
r32 = [("N = 32, Shared DQN", [fmt(dqn("shared", 32, c, "plain"), c) for c in cols32]),
       rule_row("N = 32, Max-Weight", "A32_0.9", "mw", cols32), rule_row("N = 32, LCQ", "A32_0.9", "lcq", cols32)]
out.append(table("Section VI-F. Service gaps at N = 32", cols32, r32))

# Table IX
rows = []
for lab, k in (("DQN (proposed)", "dqn_proposed"), ("Shared DQN", "shared")):
    pp = json.load(open(f"{R}/derived/{k}.json"))["power_policy"]
    for i, ch in enumerate(("weak", "middle", "strong")):
        rows.append((f"{lab}, {ch} channel", [f"{x:.2f}" for x in pp["p_low_by_channel_and_queue"][i]]))
note = "; ".join(f"{k}: P_low overall {json.load(open(f'{R}/derived/{k}.json'))['power_policy']['p_low_overall']:.2f}, P_low serves as many "
                 f"packets as P_high in {100 * json.load(open(f'{R}/derived/{k}.json'))['power_policy']['p_low_serves_as_many_as_p_high']:.1f}% of decisions"
                 for k in ("dqn_proposed", "shared", "capped_light_age_L0.5", "capped_light_age_L0.7", "shared_capped_L0.5", "shared_capped_L0.7"))
seedshare = [m["p_low_share"] for m in json.load(open(f"{R}/derived/dqn_proposed.json"))["models"].values() if "p_low_share" in m]
sharedshare = [m["p_low_share"] for m in json.load(open(f"{R}/derived/shared.json"))["models"].values() if "p_low_share" in m]
note += f". Per-model P_low share: DQN {min(seedshare):.2f}-{max(seedshare):.2f}, shared {min(sharedshare):.2f}-{max(sharedshare):.2f}."
out.append(table("Table IX. Share of P_low decisions by channel and critical queue (N = 16)", ["Short queue", "Middle queue", "Long queue"], rows, note))

# Table X and Table S5
KX = ["tput", "cplr", "nplr", "c_delay", "n_delay", "jain", "starved_share", "energy"]
def capped_rows(L, n=16):
    s = f"B{n}_{L}"; en, mn = nu(s, "exppf"), nu(s, "mlwdf"); rows = []
    for lab, k in (("DQN (proposed), LIGHT+AGE", f"capped_light_age_L{L}"), ("Shared DQN", f"shared_capped_L{L}")):
        if os.path.exists(f"{R}/derived/{k}.json") and n == 16:
            rows.append((lab, [fmt(dqn(k, n, c, "plain"), c) for c in KX]))
        else:
            rows.append((lab, [fmt(dqn(k, n, c), c) if c != "starved_share" else "-" for c in KX]))
    rows += [rule_row("Max-Weight", s, "mw_ga", KX), rule_row("LCQ", s, "lcq_ga", KX), rule_row(f"M-LWDF (nu = {mn:g})", s, f"mlwdf_nu{mn:g}", KX),
             rule_row(f"EXP/PF (nu = {en:g})", s, f"exppf_nu{en:g}", KX), rule_row("W-PF", s, "wpf", KX)]
    return rows
for L in ("0.5", "0.7"):
    out.append(table(f"Table X. Capped rate model, N = 16, Load = {L}", KX, capped_rows(L)))
for L, n in (("0.35", 16), ("0.9", 16), ("0.25", 32)):
    out.append(table(f"Table S5. Capped rate model, N = {n}, Load = {L}", KX, capped_rows(L, n)))
for L in ("0.5", "0.7"):
    out.append(table(f"Table S5. Capped rate model, N = 16, Load = {L}, other rules", KX,
                     [rule_row(l, f"B16_{L}", k, KX) for l, k in (("Round Robin", "rr"), ("Random", "random"), ("Max-SNR", "maxsnr"))]))
en7 = nu("B16_0.7", "exppf")
exp7 = rule("B16_0.7", f"exppf_nu{en7:g}", "cplr")[0]
p_dqn = stats.ttest_1samp(seeds("capped_light_age_L0.7", 16, "cplr"), exp7).pvalue
p_shared = stats.ttest_1samp(seeds("shared_capped_L0.7", 16, "cplr"), exp7).pvalue
rise = []
for L in ("0.5", "0.7"):
    s_ = f"B16_{L}"
    keys = ("wpf", "lcq_ga", "mw_ga", "mlwdf_nu%g" % nu(s_, "mlwdf"), "exppf_nu%g" % nu(s_, "exppf"))
    rise.append("Load %s %.2f" % (L, max(rule(s_, k + "_low", "cplr")[0] - rule(s_, k, "cplr")[0] for k in keys)))
note = (f"Load 0.7: DQN vs EXP/PF p = {p_dqn:.2g}; shared vs EXP/PF p = {p_shared:.2g}. "
        "Largest increase of critical loss of a rule run at P_low (percentage points): " + ", ".join(rise))
out.append(note)
cols = ["cplr", "energy"]
out.append(table("Section VI-H. Six power levels under the capped rate model (shared DQN)", cols,
                 [dqn_row(f"Load {L}, two levels", f"shared_capped_L{L}", 16, cols) for L in ("0.5", "0.7")] +
                 [dqn_row(f"Load {L}, six levels", f"shared_6levels_capped_L{L}", 16, cols) for L in ("0.5", "0.7")]))

# Section VI-H: the three changes one at a time, Load 0.35
cols = ["cplr", "c_delay"]
rows = [dqn_row(l, k, 16, cols) for l, k in (("Idealised", "isolation_idealised_L0.35"), ("Area-uniform users only", "isolation_area_L0.35"),
        ("Delayed coarse reports only", "isolation_reports_L0.35"), ("Rate cap only", "isolation_cap_L0.35"), ("All three, LIGHT", "capped_light_L0.35"),
        ("All three, LIGHT+AGE", "capped_light_age_L0.35"))]
note = f"Area-uniform vs idealised p = {welch(seeds('isolation_area_L0.35', 16, 'cplr'), seeds('isolation_idealised_L0.35', 16, 'cplr')):.2f}"
out.append(table("Section VI-H. One change at a time (N = 16, Load = 0.35)", cols, rows, note))

# Table S1
cols = ["tput", "cplr", "nplr", "jain", "energy"]
out.append(table("Table S1. W-PF critical weight (N = 16, Load = 0.9)", cols, [rule_row(f"psi_high = {w}", A, f"wpf_psi{w}", cols) for w in (1, 2, 3, 5, 7, 20)]))

# Table S2
cols = ["cplr", "tput", "nplr", "jain", "energy"]; refc = seeds("capped_light_age_L0.5", 16, "cplr"); rows = []
for lab, k in (("Proposed configuration", "capped_light_age_L0.5"), ("2,000 training episodes", "capped_2000_episodes_L0.5"),
               ("Exploration time constant 100,000 steps", "capped_eps_100k_L0.5"), ("Hidden-layer size fixed at 256", "capped_h256_L0.5"),
               ("Head-of-line delay penalty, weight 0.05", "capped_delay_penalty_0.05_L0.5"), ("Head-of-line delay penalty, weight 0.2", "capped_delay_penalty_0.2_L0.5")):
    p = "-" if k == "capped_light_age_L0.5" else f"p = {welch(seeds(k, 16, 'cplr'), refc):.2f}"
    rows.append(dqn_row(f"{lab} ({p})", k, 16, cols))
out.append(table("Table S2. Training and design checks, capped rate model (N = 16, Load = 0.5)", cols, rows))

# Table S3
rl = json.load(open(f"{R}/rules/random_loads.json")); cols = ["tput", "cplr", "nplr", "jain"]
out.append(table("Table S3. Random scheduler across loads", cols, [(k, [fmt(tuple(v[c]), c) for c in cols]) for k, v in rl.items()]))

# Table S4
rows = []
for s in ("A4_0.9", "A16_0.9", "A20_0.9", "A24_0.9", "A28_0.9", "A32_0.9", "B16_0.35", "B16_0.5", "B16_0.7", "B16_0.9", "B32_0.25"):
    for r_ in ("mlwdf", "exppf"):
        val = _rules[s]["validation_cplr"][r_] if s in _rules else json.load(open(f"{R}/rules/{s}.json"))["validation_cplr"][r_]
        sel = nu(s, r_); test = {a: rule(s, f"{r_}_nu{a}", "cplr")[0] for a in ("1", "2", "5", "10", "20")}
        best = min(test, key=test.get)
        rows.append((f"{s} {r_}", [f"{val[a]:.2f}" for a in ("1", "2", "5", "10", "20")] + [f"{sel:g}", f"{test[f'{sel:g}']:.2f}", best, f"{test[best]:.2f}"]))
out.append(table("Table S4. Priority factor nu: validation critical loss, selected value and test result",
                 ["nu=1", "nu=2", "nu=5", "nu=10", "nu=20", "selected", "test C-PLR", "best on test", "test C-PLR (best)"], rows))
out.append(table("Table S6. M-LWDF across user densities (Load = 0.9)", ["cplr", "tput", "jain"], s6))

open(os.path.join(ROOT, "TABLES.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
