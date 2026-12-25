import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pq_index import PQ

PREP = os.path.join(PQ, "prep.pkl")
BANDS = ("<0.4", "0.4-0.6", ">=0.6")
LOCS = ("coconut", "pubchem_only", "unreachable")
ALPHAS = np.exp(np.linspace(0, 6, 61))
RATIOS = (0.0, 0.25, 0.5, 0.75, 1.0)
KS = (200, 1000)
MODES = ("prior", "net", "full", "full_g", "net_g")
TOPN = 25


def softplus(v):
    return float(np.log1p(np.exp(-abs(v))) + max(v, 0.0))


def band_of(v):
    return 0 if v < 0.4 else 1 if v < 0.6 else 2


def prepare(res, ppm):
    out = []
    for r in res:
        c = r["center"]
        cm = np.abs(r["c_mass"] - c) / c * 1e6 <= ppm
        pm = np.abs(r["p_mass"] - c) / c * 1e6 <= ppm
        ci = np.flatnonzero(cm)
        pi = np.flatnonzero(pm)
        ct = int(np.flatnonzero(ci == r["c_truth"])[0]) if r["c_truth"] >= 0 and cm[r["c_truth"]] else -1
        pt = int(np.flatnonzero(pi == r["p_truth"])[0]) if r["p_truth"] >= 0 and pm[r["p_truth"]] else -1
        sumw = r["sumw"]
        scale = 1.0 / sumw if sumw > 1e-9 else 0.0
        q = dict(set=r["set"], scaffold=r["scaffold"], band=band_of(r["best_tan"]), ct=ct, pt=pt,
                 cx=r["c_nap"][ci] * scale, cn=r["c_net"][ci], px=r["p_nap"][pi] * scale, pn=r["p_net"][pi],
                 lp=np.log1p(r["p_npat"][pi].astype(np.float64)), ls=np.log1p(r["p_nsid"][pi].astype(np.float64)))
        q["loc"] = 0 if ct >= 0 else 1 if pt >= 0 else 2
        out.append(q)
    return out


def nll_base(logits, mask, truth):
    logp = torch.log_softmax(logits.masked_fill(mask, -float("inf")), 1)
    return -logp.gather(1, truth[:, None]).mean()


def fit_base(queries):
    use = [q for q in queries if q["ct"] >= 0 and len(q["cx"]) >= 2]
    width = max(len(q["cx"]) for q in use)
    x = torch.zeros(len(use), width, dtype=torch.float64)
    net = torch.zeros(len(use), width, dtype=torch.float64)
    mask = torch.ones(len(use), width, dtype=torch.bool)
    for i, q in enumerate(use):
        n = len(q["cx"])
        x[i, :n] = torch.from_numpy(q["cx"])
        net[i, :n] = torch.from_numpy(q["cn"])
        mask[i, :n] = False
    truth = torch.tensor([q["ct"] for q in use], dtype=torch.long)
    losses = [float(nll_base(float(al) * x, mask, truth)) for al in ALPHAS]
    alpha = float(ALPHAS[int(np.argmin(losses))])
    a = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a], lr=1.0, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll_base(alpha * x + torch.nn.functional.softplus(a) * net, mask, truth) + 1e-5 * a * a
        loss.backward()
        return loss

    opt.step(closure)
    return {"alpha": alpha, "w": softplus(float(a.detach()))}


def rr_of(scores, t):
    g = int((scores > scores[t]).sum())
    e = int((scores == scores[t]).sum()) - 1
    r = np.arange(g + 1, g + e + 2)
    return float(np.where(r <= TOPN, 1.0 / r, 0.0).mean())


def v1_rr(q, base):
    if q["ct"] < 0:
        return 0.0
    return rr_of(base["alpha"] * q["cx"] + base["w"] * q["cn"], q["ct"])


def select(q, ratio, k):
    sel = ratio * q["lp"] + (1 - ratio) * q["ls"]
    if len(sel) <= k:
        return np.arange(len(sel)), sel
    top = np.argpartition(-sel, k - 1)[:k]
    return np.sort(top), sel


def pmax_of(lc):
    if len(lc) == 0:
        return 0.0
    e = np.exp(lc - lc.max())
    return float(e.max() / e.sum())


def mode_term(q, base, idx, mode):
    if mode.startswith("net"):
        return base["w"] * q["pn"][idx]
    if mode.startswith("full"):
        return base["alpha"] * q["px"][idx] + base["w"] * q["pn"][idx]
    return np.zeros(len(idx))


def tier_logits(q, base, ratio, k, mode, params):
    s, delta, kappa, gamma = params
    idx, sel = select(q, ratio, k)
    lc = base["alpha"] * q["cx"] + base["w"] * q["cn"]
    lp = delta + gamma * (pmax_of(lc) - 0.5) + s * sel[idx] + kappa * mode_term(q, base, idx, mode)
    return lc, lp, idx


def tier_rr(q, base, ratio, k, mode, params, hard=False):
    if q["loc"] == 2:
        return 0.0
    lc, lp, idx = tier_logits(q, base, ratio, k, mode, params)
    if hard:
        lp = lp - 1e6
    if q["ct"] >= 0:
        t = q["ct"]
    else:
        pos = np.flatnonzero(idx == q["pt"])
        if not len(pos):
            return 0.0
        t = len(lc) + int(pos[0])
    return rr_of(np.concatenate([lc, lp]), t)


def fit_tier(queries, base, ratio, k, mode):
    use = []
    for q in queries:
        if q["loc"] == 2:
            continue
        idx, sel = select(q, ratio, k)
        if q["ct"] >= 0:
            t = q["ct"]
        else:
            pos = np.flatnonzero(idx == q["pt"])
            if not len(pos):
                continue
            t = len(q["cx"]) + int(pos[0])
        lc = base["alpha"] * q["cx"] + base["w"] * q["cn"]
        use.append((lc, sel[idx], mode_term(q, base, idx, mode), t, pmax_of(lc) - 0.5))
    width = max(len(u[0]) + len(u[1]) for u in use)
    lcs = torch.zeros(len(use), width, dtype=torch.float64)
    sels = torch.zeros(len(use), width, dtype=torch.float64)
    terms = torch.zeros(len(use), width, dtype=torch.float64)
    isp = torch.zeros(len(use), width, dtype=torch.float64)
    gate = torch.zeros(len(use), width, dtype=torch.float64)
    mask = torch.ones(len(use), width, dtype=torch.bool)
    for i, (lc, sel, term, t, g) in enumerate(use):
        nc, npp = len(lc), len(sel)
        lcs[i, :nc] = torch.from_numpy(lc)
        sels[i, nc:nc + npp] = torch.from_numpy(sel)
        terms[i, nc:nc + npp] = torch.from_numpy(term)
        isp[i, nc:nc + npp] = 1.0
        gate[i, nc:nc + npp] = g
        mask[i, :nc + npp] = False
    truth = torch.tensor([u[3] for u in use], dtype=torch.long)
    use_k = mode != "prior"
    use_g = mode.endswith("_g")
    p = torch.tensor([0.0, 0.0, 0.5 if use_k else 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        kappa = p[2] if use_k else p[2].detach() * 0
        gamma = p[3] if use_g else p[3].detach() * 0
        logits = lcs + isp * (p[1] + p[0] * sels + kappa * terms + gamma * gate)
        loss = nll_base(logits, mask, truth) + 1e-5 * (p * p).sum()
        loss.backward()
        return loss

    opt.step(closure)
    v = p.detach().numpy()
    return (float(v[0]), float(v[1]), float(v[2]) if use_k else 0.0, float(v[3]) if use_g else 0.0), len(use)


def fit_config(queries, base, mode, k):
    best = None
    for ratio in RATIOS:
        params, n = fit_tier(queries, base, ratio, k, mode)
        mrr = np.mean([tier_rr(q, base, ratio, k, mode, params) for q in queries])
        if best is None or mrr > best["train_mrr"]:
            best = {"ratio": ratio, "params": params, "train_mrr": float(mrr), "n_fit": n}
    return best


def folds_of(queries, seed=2, n_folds=5):
    _, g = np.unique([q["scaffold"] for q in queries], return_inverse=True)
    return np.random.default_rng(seed).integers(0, n_folds, g.max() + 1)[g]


def cluster_boot(diff, groups, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    _, g = np.unique(groups, return_inverse=True)
    sums = np.bincount(g, weights=diff)
    cnt = np.bincount(g)
    idx = rng.integers(0, len(cnt), (n, len(cnt)))
    bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return 100 * diff.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def run_ppm(res, ppm, log):
    qs = prepare(res, ppm)
    b_idx = [i for i, q in enumerate(qs) if q["set"] == "B"]
    a_idx = [i for i, q in enumerate(qs) if q["set"] == "A"]
    qb = [qs[i] for i in b_idx]
    qa = [qs[i] for i in a_idx]
    fold = folds_of(qb)
    rr = {"v1": {"B": np.zeros(len(qb)), "A": None}}
    for name, mode, k in [("hard", None, None)] + [(f"{m}_K{k}", m, k) for m in MODES for k in KS]:
        rr[name] = {"B": np.zeros(len(qb)), "A": None}
    chosen = {}
    for f in range(5):
        train = [q for q, g in zip(qb, fold) if g != f]
        test_idx = np.flatnonzero(fold == f)
        base = fit_base(train)
        for i in test_idx:
            rr["v1"]["B"][i] = v1_rr(qb[i], base)
        hp = (1.0, 0.0, 0.0, 0.0)
        for i in test_idx:
            rr["hard"]["B"][i] = tier_rr(qb[i], base, 0.5, 1000, "prior", hp, hard=True)
        for m in MODES:
            for k in KS:
                cfg = fit_config(train, base, m, k)
                chosen.setdefault(f"{m}_K{k}", []).append(cfg)
                for i in test_idx:
                    rr[f"{m}_K{k}"]["B"][i] = tier_rr(qb[i], base, cfg["ratio"], k, m, cfg["params"])
        log(f"fold {f} done")
    base = fit_base(qb)
    final = {}
    rr["v1"]["A"] = np.array([v1_rr(q, base) for q in qa])
    rr["hard"]["A"] = np.array([tier_rr(q, base, 0.5, 1000, "prior", (1.0, 0.0, 0.0, 0.0), hard=True) for q in qa])
    for m in MODES:
        for k in KS:
            cfg = fit_config(qb, base, m, k)
            final[f"{m}_K{k}"] = cfg
            rr[f"{m}_K{k}"]["A"] = np.array([tier_rr(q, base, cfg["ratio"], k, m, cfg["params"]) for q in qa])
    return qs, qb, qa, rr, base, final, chosen


def table(qs, rr, name, group_by):
    lines = []
    for s, qq in (("B", [q for q in qs if q["set"] == "B"]), ("A", [q for q in qs if q["set"] == "A"])):
        groups = [q["scaffold"] for q in qq]
        v1 = rr["v1"][s]
        cur = rr[name][s]
        if group_by == "all":
            subsets = [("all", np.ones(len(qq), bool))]
        elif group_by == "band":
            subsets = [(BANDS[b], np.array([q["band"] == b for q in qq])) for b in range(3)]
        else:
            subsets = [(LOCS[b], np.array([q["loc"] == b for q in qq])) for b in range(3)]
        for label, keep in subsets:
            if not keep.any():
                continue
            d = (cur - v1)[keep]
            m, lo, hi = cluster_boot(d, [g for g, u in zip(groups, keep) if u])
            lines.append((s, label, int(keep.sum()), 100 * v1[keep].mean(), 100 * cur[keep].mean(), m, lo, hi))
    return lines


def fmt(lines):
    return [f"{s} {lab:<14} n {n:4d} v1 {a:5.1f} tier {b:5.1f} gain {m:+5.2f} [{lo:+5.2f},{hi:+5.2f}]" for s, lab, n, a, b, m, lo, hi in lines]


def main():
    with open(PREP, "rb") as fh:
        res = pickle.load(fh)
    out_lines = []

    def log(x):
        print(x, flush=True)
        out_lines.append(x)

    summary = {}
    for ppm in (10.0, 5.0):
        qs, qb, qa, rr, base, final, chosen = run_ppm(res, ppm, log)
        log(f"=== ppm {ppm} base fit all-B alpha {base['alpha']:.2f} w {base['w']:.3f}")
        for name in [n for n in rr if n != "v1"]:
            for gb in ("all", "band", "loc"):
                for line in fmt(table(qs, rr, name, gb)):
                    log(f"{name:<12} {gb:<5} {line}")
        for name, cfg in final.items():
            log(f"all-B fit {name}: ratio {cfg['ratio']} s {cfg['params'][0]:.3f} delta {cfg['params'][1]:.3f} kappa {cfg['params'][2]:.3f} gamma {cfg['params'][3]:.3f} n_fit {cfg['n_fit']}")
        summary[str(ppm)] = {"final": final, "chosen": chosen, "base": base}
        with open(os.path.join(PQ, f"rr_{int(ppm)}.pkl"), "wb") as fh:
            pickle.dump({"rr": rr, "qs": [{k: q[k] for k in ("set", "scaffold", "band", "loc")} for q in qs]}, fh)
    with open(os.path.join(PQ, "eval_report.txt"), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")
    with open(os.path.join(PQ, "eval_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
