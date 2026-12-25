import json
import os
import pickle
import sys

import numpy as np
import torch

import t57_screen as t57
import v_contract as C
from v_optprep import LOOKUPS, OPT, QUERIES, pool_k14_map
from v_rank import lookup_pick, softplus

ALPHAS = np.exp(np.linspace(0, 6, 61))
GATE = {"tau": 0.9, "nmax": 2, "min_peaks": 4}
BAND_LABELS = t57.BANDS
SPECS = {
    "v1": {"nets": ["k31"]},
    "pop": {"nets": ["k31"], "pop": True},
    "libpool": {"nets": ["k31"], "ext": True},
    "gate": {"nets": ["k31"], "gate": True},
    "libpool+gate": {"nets": ["k31"], "ext": True, "gate": True},
    "ens2": {"nets": ["k31", "k127"]},
    "ens4": {"nets": ["k31", "k127", "klong31", "klong127"]},
}


def features(q, spec, excluded):
    use_ext = bool(spec.get("ext")) and len(q["ex_smi"]) > 0
    keep = ~q["ex_excl"] if excluded else np.ones(len(q["ex_smi"]), bool)
    nap = q["nap"]
    net = np.mean([q["nets"][r] for r in spec["nets"]], 0)
    logc = q["logc"]
    ids = list(q["pool_k14"])
    if use_ext:
        nap = np.concatenate([nap, q["ex_nap"][keep]])
        net = np.concatenate([net, np.mean([q["ex_nets"][r] for r in spec["nets"]], 0)[keep]])
        logc = np.concatenate([logc, np.zeros(int(keep.sum()))])
        ids = ids + [k for k, kp in zip(q["ex_k14"], keep) if kp]
    x = nap / q["sumw"] if q["sumw"] > 1e-9 else np.zeros(len(nap))
    return {"nap": nap, "x": x, "net": net, "pop": logc, "ids": np.array(ids, dtype=object), "t": q["truth"], "q": q}


def padded(feats):
    width = max(len(f["x"]) for f in feats)
    out = {k: torch.zeros(len(feats), width, dtype=torch.float64) for k in ("x", "net", "pop")}
    mask = torch.ones(len(feats), width, dtype=torch.bool)
    for i, f in enumerate(feats):
        n = len(f["x"])
        for k in out:
            out[k][i, :n] = torch.from_numpy(np.asarray(f[k], np.float64))
        mask[i, :n] = False
    truth = torch.tensor([f["t"] for f in feats], dtype=torch.long)
    return out, mask, truth


def nll(logits, mask, truth):
    logp = torch.log_softmax(logits.masked_fill(mask, -float("inf")), 1)
    return -logp.gather(1, truth[:, None]).mean()


def fit(feats, use_pop):
    t, mask, truth = padded(feats)
    losses = [float(nll(float(al) * t["x"], mask, truth)) for al in ALPHAS]
    alpha = float(ALPHAS[int(np.argmin(losses))])
    a = torch.zeros((), dtype=torch.float64, requires_grad=True)
    c = torch.zeros((), dtype=torch.float64, requires_grad=use_pop)
    params = [a, c] if use_pop else [a]
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll(alpha * t["x"] + torch.nn.functional.softplus(a) * t["net"] + c * t["pop"], mask, truth) + 1e-5 * (a * a + c * c)
        loss.backward()
        return loss

    opt.step(closure)
    return {"alpha": alpha, "a": float(a.detach()), "c": float(c.detach())}


def logits(f, comb):
    return comb["alpha"] * f["x"] + softplus(comb["a"]) * f["net"] + comb["c"] * f["pop"]


def rank_reward(scores, t, shift=0):
    greater = int((scores > scores[t]).sum())
    equal = int((scores == scores[t]).sum()) - 1
    r = np.arange(greater + 1, greater + equal + 2) + shift
    return float(np.where(r <= 25, 1.0 / r, 0.0).mean())


def rr_gated(scores, f, lookups):
    q = f["q"]
    tops = {route: [dict(c) for c in cands] for route, cands in lookups.items()}
    picks = lookup_pick(tops, q["M"], GATE)
    t = f["t"]
    above = set(f["ids"][scores > scores[t]].tolist())
    shift = 0
    for j, p in enumerate(picks):
        if p["is_truth"]:
            return 1.0 / (j + 1)
        if p["k14"] not in above:
            shift += 1
    return rank_reward(scores, t, shift)


def folds(queries):
    _, g = np.unique(t57.GROUPS["B"], return_inverse=True)
    return np.random.default_rng(2).integers(0, 5, g.max() + 1)[g]


def evaluate(queries, lookups, spec, excluded):
    scenario = "E" if excluded else "U"
    by_set = {s: [i for i, q in enumerate(queries) if q["set"] == s] for s in "AB"}
    feats = [features(q, spec, excluded) for q in queries]
    use_pop = bool(spec.get("pop"))
    gated = bool(spec.get("gate"))

    def reward(i, comb):
        s = logits(feats[i], comb)
        return rr_gated(s, feats[i], lookups[i][scenario]) if gated else rank_reward(s, feats[i]["t"])

    b_idx, a_idx = by_set["B"], by_set["A"]
    fold = folds(None)
    rr_b = np.zeros(len(b_idx))
    for k in range(5):
        train = [feats[i] for i, f in zip(b_idx, fold) if f != k]
        comb = fit(train, use_pop)
        for pos in np.flatnonzero(fold == k):
            rr_b[pos] = reward(b_idx[pos], comb)
    final = fit([feats[i] for i in b_idx], use_pop)
    rr_a = np.array([reward(i, final) for i in a_idx])
    return {"B": rr_b, "A": rr_a, "final": final}


def summarise(res, base):
    out = {}
    for s in "AB":
        groups = t57.GROUPS[s]
        bands = t57.BAND[s]
        entry = {"mrr": float(100 * res[s].mean()), "gain": boot(res[s] - base[s], groups), "bands": {}}
        for k, label in enumerate(BAND_LABELS):
            keep = bands == k
            if keep.any():
                entry["bands"][label] = {"n": int(keep.sum()), "mrr": float(100 * res[s][keep].mean()),
                                         "gain": boot((res[s] - base[s])[keep], [g for g, u in zip(groups, keep) if u])}
        out[s] = entry
    return out


def boot(diff, groups):
    mean, lo, hi, p = t57.cluster_boot(diff, groups)
    return {"mean": float(mean), "lo": float(lo), "hi": float(hi), "p": float(p)}


def fmt(g):
    return f"{g['mean']:+.2f} [{g['lo']:+.2f},{g['hi']:+.2f}]"


def line(name, mode, s):
    parts = [f"{name:<24}{mode:<10}"]
    for st in "BA":
        e = s[st]
        bands = " ".join(f"{e['bands'][l]['mrr']:5.1f}" if l in e["bands"] else "  n/a" for l in BAND_LABELS)
        parts.append(f"{st} {e['mrr']:5.1f} ({bands}) gain {fmt(e['gain'])}")
    return " | ".join(parts)


def band_gain_line(name, mode, s):
    parts = [f"{name:<24}{mode:<10}"]
    for st in "BA":
        e = s[st]
        parts.append(f"{st} band gains " + " ".join(f"{l}:{fmt(e['bands'][l]['gain'])}" if l in e["bands"] else f"{l}:n/a" for l in BAND_LABELS))
    return " | ".join(parts)


def passes(s):
    return s["B"]["gain"]["mean"] >= 0.5 and s["A"]["gain"]["mean"] >= 0.0


def combined_spec(chosen):
    spec = {"nets": ["k31"]}
    for name in chosen:
        s = SPECS[name]
        if len(s["nets"]) > len(spec["nets"]):
            spec["nets"] = s["nets"]
        for k in ("pop", "ext", "gate"):
            if s.get(k):
                spec[k] = True
    return spec


def main():
    with open(QUERIES, "rb") as fh:
        queries = pickle.load(fh)
    with open(LOOKUPS, "rb") as fh:
        lookups = pickle.load(fh)
    k14_of = pool_k14_map()
    for q, d in zip(queries, t57.SETS["A"] + t57.SETS["B"]):
        q["pool_k14"] = [k14_of[s] for s in d["pool_smiles"]]
    results, lines, band_lines = {}, [], []
    base = evaluate(queries, lookups, SPECS["v1"], True)
    zero = {s: {"mrr": float(100 * base[s].mean()), "gain": boot(base[s] - base[s], t57.GROUPS[s]), "bands": {}} for s in "AB"}
    lines.append(f"v1 reference: B-CV {100 * base['B'].mean():.2f}  A {100 * base['A'].mean():.2f}  fit {base['final']}")
    summaries = {}
    run_list = [(n, s) for n, s in SPECS.items() if n != "v1"]
    for name, spec in run_list:
        for mode, excluded in (("excluded", True), ("unexcluded", False)):
            if mode == "unexcluded" and not (spec.get("ext") or spec.get("gate")):
                continue
            res = evaluate(queries, lookups, spec, excluded)
            summaries[(name, mode)] = (summarise(res, base), res["final"])
            lines.append(line(name, mode, summaries[(name, mode)][0]))
            band_lines.append(band_gain_line(name, mode, summaries[(name, mode)][0]))
    promoted = [n for n, _ in run_list if passes(summaries[(n, "excluded")][0])]
    lines.append("D21 rule (B gain >= +0.5 and A gain >= 0, excluded evaluation): promoted " + (", ".join(promoted) or "none"))
    final_name, final_spec = "v1", SPECS["v1"]
    if promoted:
        ens = [n for n in promoted if n.startswith("ens")]
        others = [n for n in promoted if not n.startswith("ens") and n != "libpool+gate"]
        best_ens = max(ens, key=lambda n: summaries[(n, "excluded")][0]["B"]["gain"]["mean"]) if ens else None
        pieces = ([best_ens] if best_ens else []) + others
        if "libpool+gate" in promoted:
            pieces.append("libpool+gate")
        if len(pieces) > 1:
            spec = combined_spec(pieces)
            res = evaluate(queries, lookups, spec, True)
            sm = summarise(res, base)
            summaries[("combined", "excluded")] = (sm, res["final"])
            SPECS["combined"] = spec
            lines.append(line("combined(" + "+".join(pieces) + ")", "excluded", sm))
            band_lines.append(band_gain_line("combined", "excluded", sm))
            if passes(sm):
                promoted.append("combined")
        pool = [n for n in promoted]
        final_name = max(pool, key=lambda n: summaries[(n, "excluded")][0]["B"]["gain"]["mean"])
        final_spec = SPECS[final_name]
    lines.append("band gains over v1 (95% CI by scaffold bootstrap)")
    lines += band_lines
    lines.append(f"SELECTED {final_name}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OPT, "opt_report.txt"), "w") as fh:
        fh.write(text + "\n")
    out = {"selected": final_name, "spec": final_spec, "fit": summaries[(final_name, "excluded")][1] if final_name != "v1" else base["final"],
           "gate": GATE, "summaries": {f"{k[0]}|{k[1]}": v[0] for k, v in summaries.items()}, "fits": {f"{k[0]}|{k[1]}": v[1] for k, v in summaries.items()}}
    with open(os.path.join(OPT, "opt_results.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
