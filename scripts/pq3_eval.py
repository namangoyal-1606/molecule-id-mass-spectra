import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pq_eval as E
import v_contract as C
from pq_index import PQ

PQ3 = os.path.join(os.path.dirname(PQ), "pq3")
PREP3 = os.path.join(PQ3, "prep3.pkl")
COMBINER = os.path.join(C.BUILD, "kaggle_assets_v2", "combiner.json")
K = 1000
SHIFT = -3.0
RATIOS = E.RATIOS


def prepare(res):
    out = []
    for r in res:
        sumw = r["sumw"]
        scale = 1.0 / sumw if sumw > 1e-9 else 0.0
        ct = r["c_truth"]
        pt = r["p_truth"]
        q = dict(set=r["set"], scaffold=r["scaffold"], band=E.band_of(r["best_tan"]), ct=ct, pt=pt, cx=r["c_nap"] * scale, cn=r["c_net"],
                 cp=np.log(np.maximum(r["c_cnt"], 1.0)), px=r["p_nap"] * scale, pn=r["p_net"],
                 lp=np.log1p(r["p_npat"].astype(np.float64)), ls=np.log1p(r["p_nsid"].astype(np.float64)))
        q["loc"] = 0 if ct >= 0 else 1 if r["p_truth_full"] >= 0 else 2
        out.append(q)
    return out


def logits_c(q, base):
    return base["alpha"] * q["cx"] + base["w"] * q["cn"] + base["c"] * q["cp"]


def fit_base(queries):
    use = [q for q in queries if q["ct"] >= 0 and len(q["cx"]) >= 2]
    width = max(len(q["cx"]) for q in use)
    t = {k: torch.zeros(len(use), width, dtype=torch.float64) for k in ("cx", "cn", "cp")}
    mask = torch.ones(len(use), width, dtype=torch.bool)
    for i, q in enumerate(use):
        n = len(q["cx"])
        for k in t:
            t[k][i, :n] = torch.from_numpy(q[k])
        mask[i, :n] = False
    truth = torch.tensor([q["ct"] for q in use], dtype=torch.long)
    losses = [float(E.nll_base(float(al) * t["cx"], mask, truth)) for al in E.ALPHAS]
    alpha = float(E.ALPHAS[int(np.argmin(losses))])
    a = torch.zeros((), dtype=torch.float64, requires_grad=True)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, c], lr=1.0, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = E.nll_base(alpha * t["cx"] + torch.nn.functional.softplus(a) * t["cn"] + c * t["cp"], mask, truth) + 1e-5 * (a * a + c * c)
        loss.backward()
        return loss

    opt.step(closure)
    return {"alpha": alpha, "w": E.softplus(float(a.detach())), "c": float(c.detach())}


def v2_rr(q, base):
    if q["ct"] < 0:
        return 0.0
    return E.rr_of(logits_c(q, base), q["ct"])


def tier_term(q, base, idx):
    return base["alpha"] * q["px"][idx] + base["w"] * q["pn"][idx]


def tier_rr(q, base, ratio, params, shift=0.0):
    if q["loc"] == 2:
        return 0.0
    s, delta, kappa = params
    idx, sel = E.select(q, ratio, K)
    lc = logits_c(q, base)
    lp = delta + shift + s * sel[idx] + kappa * tier_term(q, base, idx)
    if q["ct"] >= 0:
        t = q["ct"]
    else:
        pos = np.flatnonzero(idx == q["pt"])
        if not len(pos):
            return 0.0
        t = len(lc) + int(pos[0])
    return E.rr_of(np.concatenate([lc, lp]), t)


def fit_tier(queries, base, ratio):
    use = []
    for q in queries:
        if q["loc"] == 2:
            continue
        idx, sel = E.select(q, ratio, K)
        if q["ct"] >= 0:
            t = q["ct"]
        else:
            pos = np.flatnonzero(idx == q["pt"])
            if not len(pos):
                continue
            t = len(q["cx"]) + int(pos[0])
        use.append((logits_c(q, base), sel[idx], tier_term(q, base, idx), t))
    width = max(len(u[0]) + len(u[1]) for u in use)
    lcs, sels, terms, isp = (torch.zeros(len(use), width, dtype=torch.float64) for _ in range(4))
    mask = torch.ones(len(use), width, dtype=torch.bool)
    for i, (lc, sel, term, t) in enumerate(use):
        nc, npp = len(lc), len(sel)
        lcs[i, :nc] = torch.from_numpy(lc)
        sels[i, nc:nc + npp] = torch.from_numpy(sel)
        terms[i, nc:nc + npp] = torch.from_numpy(term)
        isp[i, nc:nc + npp] = 1.0
        mask[i, :nc + npp] = False
    truth = torch.tensor([u[3] for u in use], dtype=torch.long)
    p = torch.tensor([0.0, 0.0, 0.5], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = lcs + isp * (p[1] + p[0] * sels + p[2] * terms)
        loss = E.nll_base(logits, mask, truth) + 1e-5 * (p * p).sum()
        loss.backward()
        return loss

    opt.step(closure)
    v = p.detach().numpy()
    return (float(v[0]), float(v[1]), float(v[2])), len(use)


def fit_config(queries, base):
    best = None
    for ratio in RATIOS:
        params, n = fit_tier(queries, base, ratio)
        mrr = np.mean([tier_rr(q, base, ratio, params) for q in queries])
        if best is None or mrr > best["train_mrr"]:
            best = {"ratio": ratio, "params": params, "train_mrr": float(mrr), "n_fit": n}
    return best


def summarize(qs, rr_v2, rr_tier, label, log):
    for s in ("B", "A"):
        sel = [i for i, q in enumerate(qs) if q["set"] == s]
        qq = [qs[i] for i in sel]
        groups = [q["scaffold"] for q in qq]
        v = rr_v2[sel]
        t = rr_tier[sel]
        sets = [("all", "all", np.ones(len(qq), bool))]
        sets += [("loc", E.LOCS[b], np.array([q["loc"] == b for q in qq])) for b in range(3)]
        sets += [("band", E.BANDS[b], np.array([q["band"] == b for q in qq])) for b in range(3)]
        for kind, lab, keep in sets:
            if not keep.any():
                continue
            m, lo, hi = E.cluster_boot((t - v)[keep], [g for g, u in zip(groups, keep) if u])
            log(f"{label:<14} {s} {kind:<4} {lab:<13} n {int(keep.sum()):4d} v2 {100 * v[keep].mean():5.1f} v3 {100 * t[keep].mean():5.1f} gain {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}]")


def main():
    with open(PREP3, "rb") as fh:
        res = pickle.load(fh)
    qs = prepare(res)
    lines = []

    def log(x):
        print(x, flush=True)
        lines.append(x)

    b_idx = [i for i, q in enumerate(qs) if q["set"] == "B"]
    a_idx = [i for i, q in enumerate(qs) if q["set"] == "A"]
    qb = [qs[i] for i in b_idx]
    fold = E.folds_of(qb)
    n = len(qs)
    rr_v2 = np.zeros(n)
    rr_t = {sh: np.zeros(n) for sh in (0.0, SHIFT)}
    chosen = []
    for f in range(5):
        train = [q for q, g in zip(qb, fold) if g != f]
        base = fit_base(train)
        cfg = fit_config(train, base)
        chosen.append(dict(base=base, ratio=cfg["ratio"], params=cfg["params"]))
        for pos in np.flatnonzero(fold == f):
            i = b_idx[pos]
            rr_v2[i] = v2_rr(qs[i], base)
            for sh in rr_t:
                rr_t[sh][i] = tier_rr(qs[i], base, cfg["ratio"], cfg["params"], sh)
        log(f"fold {f} base {base} ratio {cfg['ratio']} s {cfg['params'][0]:.3f} delta {cfg['params'][1]:.3f} kappa {cfg['params'][2]:.3f}")
    base_all = fit_base(qb)
    cfg_all = fit_config(qb, base_all)
    comb = C.load_json(COMBINER)
    base_prod = {"alpha": comb["alpha"], "w": E.softplus(comb["a"]), "c": comb["c"]}
    cfg_prod = fit_config(qb, base_prod)
    log(f"all-B refit base {base_all}; ratio {cfg_all['ratio']} s {cfg_all['params'][0]:.3f} delta {cfg_all['params'][1]:.3f} kappa {cfg_all['params'][2]:.3f}")
    log(f"production base (combiner.json) {base_prod}; ratio {cfg_prod['ratio']} s {cfg_prod['params'][0]:.3f} delta {cfg_prod['params'][1]:.3f} kappa {cfg_prod['params'][2]:.3f} n_fit {cfg_prod['n_fit']}")
    for i in a_idx:
        rr_v2[i] = v2_rr(qs[i], base_prod)
        for sh in rr_t:
            rr_t[sh][i] = tier_rr(qs[i], base_prod, cfg_prod["ratio"], cfg_prod["params"], sh)
    log("=== B: 5-fold CV by scaffold (base and tier refit per fold); A: production fit on all B, never tuned on A")
    log(f"--- delta shift {SHIFT}")
    summarize(qs, rr_v2, rr_t[SHIFT], f"shift {SHIFT:+.0f}", log)
    log("--- delta shift 0 (for reference)")
    summarize(qs, rr_v2, rr_t[0.0], "shift +0", log)
    rr_prod_b = np.array([tier_rr(qs[i], base_prod, cfg_prod["ratio"], cfg_prod["params"], SHIFT) for i in b_idx])
    v2_prod_b = np.array([v2_rr(qs[i], base_prod) for i in b_idx])
    log(f"B in-sample with production fit: v2 {100 * v2_prod_b.mean():.1f} v3(shift {SHIFT:+.0f}) {100 * rr_prod_b.mean():.1f}")
    log("--- shift sweep, production fit, B in-sample / A")
    for sh in (0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -100.0):
        rb = np.array([tier_rr(qs[i], base_prod, cfg_prod["ratio"], cfg_prod["params"], sh) for i in b_idx])
        ra = np.array([tier_rr(qs[i], base_prod, cfg_prod["ratio"], cfg_prod["params"], sh) for i in a_idx])
        va = np.array([v2_rr(qs[i], base_prod) for i in a_idx])
        locb = np.array([qs[i]["loc"] for i in b_idx])
        cob = (rb - v2_prod_b)[locb == 0].mean() * 100
        log(f"shift {sh:+7.1f} | B all {100 * rb.mean():5.1f} (v2 {100 * v2_prod_b.mean():5.1f}) coconut-truth change {cob:+5.2f} pubchem-only MRR {100 * rb[locb == 1].mean():5.1f} | A all {100 * ra.mean():5.1f} (v2 {100 * va.mean():5.1f})")
    with open(os.path.join(PQ3, "eval3_report.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    out = {"ratio": cfg_prod["ratio"], "s": cfg_prod["params"][0], "delta": cfg_prod["params"][1], "kappa": cfg_prod["params"][2],
           "shift": SHIFT, "k": K, "base": base_prod, "cv_folds": chosen}
    with open(os.path.join(PQ3, "eval3_params.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
