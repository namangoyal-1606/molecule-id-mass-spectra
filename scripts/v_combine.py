import argparse
import os
import pickle
import sys

import numpy as np
import torch

import t57_screen as t57
import v_rank
from v_contract import COMBINER_JSON, EVAL, RUNS, load_json, save_json

VARIANTS = ("v1", "v2")
ALPHAS = np.exp(np.linspace(0, 6, 61))


def query_data(subset, scores):
    index = {key: i for i, key in enumerate(scores["keys"])}
    out = []
    for d in t57.SETS[subset]:
        nap = np.asarray(t57.nap(d), np.float64)
        sumw = float(d["W"].sum())
        net = np.asarray(scores["real"][index[(d["set"], d["ik"])]], np.float64)
        assert len(net) == len(nap)
        x = nap / sumw if sumw > 1e-9 else np.zeros(len(nap))
        out.append({"nap": nap, "sumw": sumw, "x": x, "net": net, "t": d["truth"]})
    return out


def padded(queries):
    width = max(len(q["x"]) for q in queries)
    x = torch.zeros(len(queries), width, dtype=torch.float64)
    net = torch.zeros(len(queries), width, dtype=torch.float64)
    mask = torch.ones(len(queries), width, dtype=torch.bool)
    for i, q in enumerate(queries):
        n = len(q["x"])
        x[i, :n] = torch.from_numpy(q["x"])
        net[i, :n] = torch.from_numpy(q["net"])
        mask[i, :n] = False
    truth = torch.tensor([q["t"] for q in queries], dtype=torch.long)
    return x, net, mask, truth


def mean_nll(logits, mask, truth):
    logp = torch.log_softmax(logits.masked_fill(mask, -float("inf")), 1)
    return -logp.gather(1, truth[:, None]).mean()


def fit(queries):
    x, net, mask, truth = padded(queries)
    losses = [float(mean_nll(float(al) * x, mask, truth)) for al in ALPHAS]
    alpha = float(ALPHAS[int(np.argmin(losses))])
    z = alpha * x
    pmax = torch.softmax(z.masked_fill(mask, -float("inf")), 1).amax(1, keepdim=True)
    combs = {}
    for variant in VARIANTS:
        a = torch.zeros((), dtype=torch.float64, requires_grad=True)
        b = torch.zeros((), dtype=torch.float64, requires_grad=variant == "v2")
        params = [a, b] if variant == "v2" else [a]
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            weight = torch.nn.functional.softplus(a + b * (pmax - 0.5))
            loss = mean_nll(z + weight * net, mask, truth) + 1e-5 * (a * a + b * b)
            loss.backward()
            return loss

        opt.step(closure)
        combs[variant] = {"variant": variant, "alpha": alpha, "a": float(a.detach()), "b": float(b.detach())}
    return combs


def score_rr(query, comb):
    return t57.rr(v_rank.combine(query["nap"], query["sumw"], query["net"], comb), query["t"])


def base_rrs(queries):
    return {"nap": np.array([t57.rr(q["nap"], q["t"]) for q in queries]),
            "net": np.array([t57.rr(q["net"], q["t"]) for q in queries])}


def cross_validated(queries):
    _, g = np.unique(t57.GROUPS["B"], return_inverse=True)
    fold = np.random.default_rng(2).integers(0, 5, g.max() + 1)[g]
    rrs = base_rrs(queries)
    for v in VARIANTS:
        rrs[v] = np.zeros(len(queries))
    for k in range(5):
        combs = fit([q for q, f in zip(queries, fold) if f != k])
        for i in np.flatnonzero(fold == k):
            for v in VARIANTS:
                rrs[v][i] = score_rr(queries[i], combs[v])
    return rrs


def boot(diff, groups):
    mean, lo, hi, p = t57.cluster_boot(diff, groups)
    return {"mean": float(mean), "lo": float(lo), "hi": float(hi), "p": float(p)}


def summarise(rrs, subset):
    groups = t57.GROUPS[subset]
    out = {"n": len(rrs["nap"]), "mrr": {k: float(100 * v.mean()) for k, v in rrs.items()}}
    for name, new, old in (("v1_nap", "v1", "nap"), ("v2_nap", "v2", "nap"), ("v2_v1", "v2", "v1")):
        out[name] = boot(rrs[new] - rrs[old], groups)
    bands = {}
    for k, label in enumerate(t57.BANDS):
        keep = t57.BAND[subset] == k
        if keep.any():
            bands[label] = {"n": int(keep.sum()),
                            **boot((rrs["v2"] - rrs["v1"])[keep], [s for s, use in zip(groups, keep) if use])}
    out["v2_v1_bands"] = bands
    return out


def report_lines(title, s):
    def show(d):
        return "{mean:+.2f} [{lo:+.2f}, {hi:+.2f}] p {p:.4f}".format(**d)

    lines = ["{} n {} | MRR@25 NAP {nap:.1f} | net alone {net:.1f} | v1 {v1:.1f} | v2 {v2:.1f}".format(title, s["n"], **s["mrr"])]
    for name, label in (("v1_nap", "v1 - NAP"), ("v2_nap", "v2 - NAP"), ("v2_v1", "v2 - v1")):
        lines.append(f"{title} {label}: {show(s[name])}")
    for label, d in s["v2_v1_bands"].items():
        lines.append(f"{title} v2 - v1 band {label} n {d['n']}: {show(d)}")
    return lines


def choose_run(names):
    best, best_val, lines = None, -float("inf"), []
    for name in names:
        val = load_json(os.path.join(RUNS, name, "val.json"))
        kill = load_json(os.path.join(EVAL, f"killtests_{name}.json"))
        if val is None or kill is None:
            lines.append(f"run {name}: not eligible, missing {'val.json' if val is None else 'killtests json'}")
            continue
        ok = bool(kill["pass_shuffle"] and kill["pass_molonly"])
        lines.append(f"run {name}: val_mrr_N {val['val_mrr_N']} shuffle {kill['pass_shuffle']} molonly {kill['pass_molonly']}")
        if ok and val["val_mrr_N"] > best_val:
            best, best_val = name, val["val_mrr_N"]
    return best, lines


def evaluate(run, scores_path, kill_path, val_path):
    with open(scores_path, "rb") as fh:
        scores = pickle.load(fh)
    kill = load_json(kill_path)
    val = load_json(val_path)
    assert kill is not None and val is not None
    assert scores["run"] == run and kill["run"] == run
    qb, qa = query_data("B", scores), query_data("A", scores)
    b = summarise(cross_validated(qb), "B")
    final = fit(qb)
    ra = base_rrs(qa)
    for v in VARIANTS:
        ra[v] = np.array([score_rr(q, final[v]) for q in qa])
    a = summarise(ra, "A")
    passed = bool(kill["pass_shuffle"] and kill["pass_molonly"])
    variant = "v0"
    if passed and b["v1_nap"]["lo"] > 0 and a["v1_nap"]["mean"] >= 0:
        variant = "v1"
        if b["v2_v1"]["mean"] >= 0.5 and a["v2_v1"]["mean"] >= 0:
            variant = "v2"
    lines = [f"run {run} val_mrr_N {val['val_mrr_N']} pass_shuffle {kill['pass_shuffle']} pass_molonly {kill['pass_molonly']}"]
    lines += report_lines("B-CV", b) + report_lines("A", a)
    fits = {}
    for v in VARIANTS:
        c = final[v]
        fits[v] = {"alpha": c["alpha"], "a": c["a"], "b": c["b"], "softplus_a": v_rank.softplus(c["a"])}
        lines.append(f"all-B fit {v}: alpha {c['alpha']:.4f} softplus(a) {fits[v]['softplus_a']:.4f} a {c['a']:.4f} b {c['b']:.4f}")
    chosen = final.get(variant, {"alpha": 0, "a": 0, "b": 0})
    result = {"variant": variant, "run": run, "alpha": chosen["alpha"], "a": chosen["a"], "b": chosen["b"],
              "metrics": {"B_cv": b, "A": a, "fits": fits, "val": val,
                          "pass_shuffle": kill["pass_shuffle"], "pass_molonly": kill["pass_molonly"]}}
    return result, lines


def main(argv):
    ap = argparse.ArgumentParser()
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--runs")
    which.add_argument("--run")
    ap.add_argument("--scores")
    ap.add_argument("--killtests")
    ap.add_argument("--val")
    ap.add_argument("--out", default=COMBINER_JSON)
    args = ap.parse_args(argv)
    lines = []
    run = args.run
    if args.runs:
        run, lines = choose_run([r for r in args.runs.split(",") if r])
    if run is None:
        result = {"variant": "v0", "run": None, "alpha": 0, "a": 0, "b": 0,
                  "metrics": {"reason": "no run passed the kill tests"}}
        lines.append("no run passed the kill tests")
    else:
        result, more = evaluate(
            run,
            args.scores or os.path.join(EVAL, f"netscores_{run}.pkl"),
            args.killtests or os.path.join(EVAL, f"killtests_{run}.json"),
            args.val or os.path.join(RUNS, run, "val.json"))
        lines += more
    save_json(args.out, result)
    lines.append(f"PROMOTED {result['variant']} run {result['run']}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "combine_report.txt"), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
