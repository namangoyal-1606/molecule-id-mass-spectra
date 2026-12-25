# T57: screening tests for kept papers (casmi/test_plan.md), on the cache of t56 (rebuilt records, audit fixes applied).
# SYMMETRIC protocol everywhere: templates with Tanimoto >= 0.9 to ANY pool candidate are dropped (audit item 19), then the top 10 per route are used.
# All constants below were fixed before any result was seen. A = 250 np-examples molecules, B = simulator molecules found in COCONUT.
# Combined tests: score = z(log baseline) + a * z(feature); a is chosen on the OTHER set (B for A, A for B).
import multiprocessing as mp
import os, pickle, sys
import numpy as np

ROOT = os.path.expanduser("~/projects/ml_study")
Z = pickle.load(open(f"{ROOT}/data/work/v2/screen_cache.pkl", "rb"))
C, FREQ = Z["cache"], Z["freq"]
K = 10

def unpack(x):
    return np.unpackbits(x, axis=1)[:, :2048].astype(np.float32)

for d in C:
    tm = []
    for rt in ("pos", "neg", "na"):
        if rt not in d["routes"]:
            continue
        R = d["routes"][rt]
        keep = [k for k in range(len(R["m1"])) if d["P"] == 0 or R["tan"][k].max() < 0.9][:K]
        tb = unpack(R["bits"])
        for pos, k in enumerate(keep):
            others = [j for j in keep if j != k]
            nxt = R["m1"][keep[pos + 1]] if pos + 1 < len(keep) else 0.0
            tm.append(dict(rt=rt, k=k, pos=pos, w=float(R["m1"][k]), gap=float(R["m1"][k] - nxt), rel=float(R["m1"][k] / max(R["m1"][keep[0]], 1e-9)),
                           tan=R["tan"][k].astype(np.float64), bits=tb[k], counts=R["counts"][k], mass=float(R["mass"][k]),
                           ttmean=float(np.mean([R["tt"][k][j] for j in others])) if others else 0.0,
                           ncopy=max(1, int(sum(R["tt"][k][j] >= 0.8 for j in keep)))))
    d["tm"] = tm
    d["W"] = np.array([t["w"] for t in tm])
    d["T"] = np.stack([t["tan"] for t in tm]) if tm else np.zeros((0, d["P"]))
    if tm:
        tb_ = np.stack([t["bits"] for t in tm]); i_ = tb_ @ tb_.T; n_ = tb_.sum(1)
        d["TT"] = i_ / np.maximum(n_[:, None] + n_[None, :] - i_, 1)

# ONE shared query filter for every script: truth in pool, at least one template, at least two candidates; B only when in COCONUT
SETS = {s: [d for d in C if d["set"] == s and (s == "A" or d["in_coconut"]) and d["truth"] is not None and d["tm"] and d["P"] >= 2] for s in "AB"}
BANDS = ("<0.4", "0.4-0.6", ">=0.6")
def band(d):
    v = max(t["tan"][d["truth"]] for t in d["tm"])
    return 0 if v < 0.4 else 1 if v < 0.6 else 2
BAND = {s: np.array([band(d) for d in v]) for s, v in SETS.items()}

def cluster_boot(diff, groups, n=4000, seed=0):
    """bootstrap over scaffold groups: (mean change, low, high, two-sided p)"""
    rng = np.random.default_rng(seed)
    _, g = np.unique(groups, return_inverse=True)
    sums = np.bincount(g, weights=diff); cnt = np.bincount(g)
    idx = rng.integers(0, len(cnt), (n, len(cnt)))
    bs = sums[idx].sum(1) / cnt[idx].sum(1)
    p = min(1.0, 2 * max(1 / n, min((bs <= 0).mean(), (bs >= 0).mean())))
    return 100 * diff.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), p
GROUPS = {s: [d["scaffold"] for d in v] for s, v in SETS.items()}

def rr(sc, t):
    if t is None:
        return 0.0
    g = int((sc > sc[t]).sum()); e = int((sc == sc[t]).sum()) - 1
    r = np.arange(g + 1, g + e + 2)
    return float(np.where(r <= 25, 1.0 / r, 0.0).mean())

def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)

def base(d):
    return d["W"] @ d["T"] if len(d["tm"]) else np.zeros(d["P"])

# ---------- replacement scorers
def nap(d): return d["W"] @ (1 / (1 + np.exp(-9 * (d["T"] - 0.6))))
def decay(l):
    return lambda d: d["W"] @ np.exp(-l * (1 - d["T"]))
def hop(beta):
    def f(d):
        e = np.exp(beta * (d["W"] - d["W"].max()))
        return e @ d["T"]
    return f
def hop_gap(d):
    s = np.sort(d["W"])[::-1]
    gap = s[0] - s[1] if len(s) > 1 else s[0]
    return hop(1.0 / (gap + 0.05))(d)
def seqw(d):
    return (d["W"] / np.array([t["ncopy"] for t in d["tm"]])) @ d["T"]
def sizecorr(d):
    T = d["T"]
    z = (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-9)
    return d["W"] @ z
def topk(k):
    def f(d):
        idx = np.argsort(-d["W"])[:k]
        return d["W"][idx] @ d["T"][idx]
    return f
def maxvote(d): return (d["W"][:, None] * d["T"]).max(0)

REPL = {"NAP sigmoid": nap, 
        "Hopfield beta=1 [PC4]": hop(1.0), "Hopfield beta=5 [PC4]": hop(5.0), "Hopfield beta=20 [PC4]": hop(20.0), "Hopfield beta from gap [PC4]": hop_gap,
        "near-copy weights 1/n [PT9]": seqw, "z-score over the pool (not PT7 as planned)": sizecorr, "best single vote (max)": maxvote, "only top-3 by M1": topk(3)}

# ---------- candidate features (scored alone, and added to the baseline)
def cbits(d): return unpack(d["bits"])
def soft_tan(B, p):
    mn = (np.minimum(B, p)).sum(1); mx = (np.maximum(B, p)).sum(1)
    return mn / np.maximum(mx, 1e-9)
def colbert(d):  # RA11: every candidate part takes the best weight of a template that has it
    W = d["W"] / max(d["W"].max(), 1e-9)
    s = np.max(W[:, None] * np.stack([t["bits"] for t in d["tm"]]), 0)
    B = cbits(d)
    return (B @ s) / np.maximum(B.sum(1), 1)
def parts_vote(d):  # per-part weighted share of templates (AlphaFold-like per-part trust, untrained)
    p = d["W"] @ np.stack([t["bits"] for t in d["tm"]]) / max(d["W"].sum(), 1e-9)
    return soft_tan(cbits(d), p)
def _qp(d):
    TB = np.stack([t["bits"] for t in d["tm"]]); B = cbits(d)
    cols = (TB.sum(0) + B.sum(0)) > 0
    return TB[:, cols], B[:, cols], cols, d["W"] / max(d["W"].sum(), 1e-9)
def rag_token(d):  # RA2: each part may come from a different template
    TB, B, cols, pi = _qp(d)
    q = np.clip(pi @ TB, 0.05, 0.95)
    return B @ np.log(q) + (1 - B) @ np.log(1 - q)
def rag_seq(d):  # RA2: one template explains the whole candidate
    TB, B, cols, pi = _qp(d)
    Q = np.where(TB > 0, 0.9, 0.05)
    L = np.log(pi + 1e-12)[None, :] + B @ np.log(Q).T + (1 - B) @ np.log(1 - Q).T
    m = L.max(1)
    return m + np.log(np.exp(L - m[:, None]).sum(1))
def memgate(d):  # OF3: gate between copying template parts and the natural-product background, gate = best M1
    TB, B, cols, pi = _qp(d)
    z = min(float(d["W"].max()), 1.0)
    q = np.clip(z * (pi @ TB) + (1 - z) * FREQ[cols], 0.02, 0.98)
    return B @ np.log(q) + (1 - B) @ np.log(1 - q)
def restraints(d):  # PT4: product of bell curves over counts (C, O, N, rings, heavy atoms)
    X = np.stack([t["counts"] for t in d["tm"]]); w = d["W"] / max(d["W"].sum(), 1e-9)
    mu = w @ X; var = w @ (X - mu) ** 2 + 0.25
    return -0.5 * ((d["counts"] - mu) ** 2 / var).sum(1)
def np_prior(d):  # TC14 stand-in: mean log background frequency of the candidate's parts
    B = cbits(d)
    return (B @ np.log(FREQ)) / np.maximum(B.sum(1), 1)
def masked_ratio(d):  # TC1 stand-in: log ratio of the parts that differ from the top template
    t = d["tm"][int(np.argmax(d["W"]))]["bits"]; B = cbits(d); lf = np.log(FREQ)
    add, rem = B * (1 - t), (1 - B) * t
    return (add @ lf) / np.maximum(add.sum(1), 1) - (rem @ lf) / np.maximum(rem.sum(1), 1)
def family(d):  # TC2 stand-in: part frequencies inside the template family (all top-10, unweighted), log-likelihood
    TB, B, cols, pi = _qp(d)
    q = (TB.sum(0) + FREQ[cols]) / (len(TB) + 1)
    return B @ np.log(q) + (1 - B) @ np.log(1 - q)

FEATS = {"mean best match per part [RA11 form]": colbert, "weighted centroid of template parts": parts_vote, "per-part mixture [RA2 token]": rag_token,
         "whole-template mixture [RA2 sequence]": rag_seq, "copy-or-background gate [OF3]": memgate, "count restraints [PT4]": restraints,
         "natural-product prior [TC14]": np_prior, "added vs removed part frequency [TC1 stand-in]": masked_ratio, "template-family model [TC2]": family}
GRID = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

def of8_fit(v):  # OF8: weight = P(template is close to the truth | M1), counted on the other set
    m = np.concatenate([d["W"] for d in v]); y = np.concatenate([d["T"][:, d["truth"]] >= 0.5 for d in v])
    edges = np.quantile(m, np.linspace(0.1, 0.9, 9)); b = np.searchsorted(edges, m)
    return edges, np.array([(y[b == i].sum() + 1) / ((b == i).sum() + 2) for i in range(10)])
def of8(d, q):
    edges, p = q
    return p[np.searchsorted(edges, d["W"])] @ d["T"]
TBIN = np.linspace(0, 1, 11)
def ristad_fit(v):  # histogram likelihood ratio of Tanimoto (truth vs decoys), forced non-decreasing
    ht, hd = np.ones(10), np.ones(10)
    for d in v:
        b = np.clip(np.digitize(d["T"], TBIN) - 1, 0, 9); m = np.ones(d["P"], bool); m[d["truth"]] = False
        for k in range(len(d["W"])):
            ht[b[k, d["truth"]]] += d["W"][k]
            np.add.at(hd, b[k][m], d["W"][k] / m.sum())
    return np.maximum.accumulate((ht / ht.sum()) / (hd / hd.sum()))
def ristad(d, lr):
    return d["W"] @ lr[np.clip(np.digitize(d["T"], TBIN) - 1, 0, 9)]
def decay_fit(v):
    return max((1.0, 2.0, 3.0, 5.0, 8.0), key=lambda l: np.mean([rr(decay(l)(d), d["truth"]) for d in v]))
def decay_use(d, l):
    return decay(l)(d)
def chain(d):  # PC5: a template may reach a candidate through one intermediate template
    return d["W"] @ np.max(d["TT"][:, :, None] * d["T"][None, :, :], 1)
REPL["chain through a middle template [PC5]"] = chain
FITTED = {"likelihood-ratio weights from M1 [OF8]": (of8_fit, of8), "learned Tanimoto ratio [Ristad-like]": (ristad_fit, ristad), "decay, rate chosen on other set [PM3-like]": (decay_fit, decay_use)}

def run_fitted(name):
    fit, use = FITTED[name]; out = {}
    for s, other in (("A", "B"), ("B", "A")):
        par = fit(SETS[other])
        out[s] = np.array([rr(use(d, par), d["truth"]) for d in SETS[s]])
    return name, out

def run_repl(name):
    f = REPL[name]
    return name, {s: np.array([rr(f(d) if len(d["tm"]) else np.zeros(d["P"]), d["truth"]) for d in v]) for s, v in SETS.items()}

def run_feat(name):
    f = FEATS[name]; alone, comb = {}, {}
    for s, v in SETS.items():
        al, cm, auc = [], [], []
        for d in v:
            x = np.asarray(f(d), float); b = zs(np.log(base(d) + 1e-3)); z = zs(x)
            al.append(rr(x, d["truth"])); cm.append([rr(b + a * z, d["truth"]) for a in GRID])
            if True:
                o = np.delete(x, d["truth"]); auc.append(((o < x[d["truth"]]).sum() + 0.5 * (o == x[d["truth"]]).sum()) / len(o))
        alone[s] = (np.array(al), float(np.mean(auc))); comb[s] = np.array(cm)
    res = {}
    for s, other in (("A", "B"), ("B", "A")):
        i = int(np.argmax(comb[other].mean(0)))
        res[s] = (comb[s][:, i], GRID[i])
    return name, alone, res

def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed); d = b - a
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

if __name__ == "__main__":
    with mp.get_context("fork").Pool(11) as p:
        b0 = {s: np.array([rr(base(d), d["truth"]) for d in v]) for s, v in SETS.items()}
        print("queries", {s: len(v) for s, v in SETS.items()}, "| baseline MRR@25 (symmetric)", {s: round(100 * x.mean(), 1) for s, x in b0.items()})
        print("queries per band", {s: dict(zip(BANDS, np.bincount(BAND[s], minlength=3).tolist())) for s in SETS})
        rows = [(n, r, "") for n, r in p.map(run_repl, list(REPL))] + [(n, r, "") for n, r in p.map(run_fitted, list(FITTED))]
        alone_lines = []
        for name, al, res in p.map(run_feat, list(FEATS)):
            rows.append((name + " (added)", {s: res[s][0] for s in "AB"}, f"weight B {res['B'][1]} A {res['A'][1]}"))
            alone_lines.append(f"{name:48s}" + "".join(f" | {s}: MRR {100*al[s][0].mean():5.1f} AUC {al[s][1]:.2f}" for s in "BA"))
        stats = {s: [cluster_boot(r[s] - b0[s], GROUPS[s]) for _, r, _ in rows] for s in "AB"}
        passed = {}
        for s in "AB":  # Holm over every comparison on that set
            order = np.argsort([x[3] for x in stats[s]]); ok = np.zeros(len(rows), bool)
            for k, i in enumerate(order):
                if stats[s][i][3] > 0.05 / (len(rows) - k):
                    break
                ok[i] = True
            passed[s] = ok
        print(f"\n== change in MRR against the baseline [95% interval, scaffold bootstrap]; * = survives Holm over {len(rows)} comparisons; bands = change per closeness band (read only)")
        for i, (name, r, note) in enumerate(rows):
            out = f"{name:52s}"
            for s in "BA":
                m, lo, hi, pv = stats[s][i]
                bd = " ".join(f"{100*(r[s]-b0[s])[BAND[s]==k].mean():+.1f}" if (BAND[s] == k).any() else "-" for k in range(3))
                out += f" | {s}: {m:+5.1f} [{lo:+5.1f},{hi:+5.1f}]{'*' if passed[s][i] else ' '} bands {bd}"
            print(out + ("  " + note if note else ""))
        print("\n== candidate features alone (chance AUC 0.5)")
        print("\n".join(alone_lines))
