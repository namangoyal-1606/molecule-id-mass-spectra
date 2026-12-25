import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import GetPeriodicTable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v_contract as C

try:
    import t57_screen as t57
except ImportError:
    t57 = None

RDLogger.DisableLog("rdApp.*")

A2 = os.path.join(C.ROOT, "data", "work", "arch2")
SCORES_PATH = os.path.join(A2, "frag_scores.pkl")
PT = GetPeriodicTable()
HM, EM, NH3, FORMATE = 1.00782503, 0.000549, 17.02655, 46.005479
TOL, MIN_INT = 0.01, 0.01
WORKERS = 4
GRID = np.linspace(0, 10, 101)
SCORE_NAMES = ("CE", "S1")


def merge(specs, gap=0.01):
    mz = np.concatenate([s[0] for s in specs])
    it = np.concatenate([s[1] for s in specs])
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    out_mz, out_it, k = [], [], 0
    while k < len(mz):
        j = k
        while j + 1 < len(mz) and mz[j + 1] - mz[j] <= gap:
            j += 1
        w = it[k:j + 1]
        out_mz.append(float(np.average(mz[k:j + 1], weights=w)))
        out_it.append(float(w.max()))
        k = j + 1
    return np.array(out_mz), np.array(out_it)


def prep(mz, it, pm):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    keep = (it >= MIN_INT) & (mz < pm - 1.5)
    order = np.argsort(mz[keep])
    return mz[keep][order], np.sqrt(it[keep][order])


def query_routes(spectra):
    found = {"pos": [], "neg": []}
    for s in spectra:
        adduct = s["adduct"]
        if adduct in ("[M+H]+", "[M+NH4]+"):
            route, pm = "pos", s["precursor_mz"] - (NH3 if adduct == "[M+NH4]+" else 0.0)
        elif adduct in ("[M-H]-", "[M+CH2O2-H]-"):
            route, pm = "neg", s["precursor_mz"] - (FORMATE if adduct == "[M+CH2O2-H]-" else 0.0)
        else:
            continue
        mz, it = prep(s["mzs"], s["ints"], pm)
        if len(mz) >= 3:
            found[route].append((mz, it, pm))
    routes = {}
    for route, items in found.items():
        if items:
            qm, qs = merge([(a, b) for a, b, _ in items])
            routes[route] = (qm, qs, float(np.median([x[2] for x in items])))
    return routes


def fragments(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    n = m.GetNumAtoms()
    atom_mass = [PT.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * HM for a in m.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.IsInRing()) for b in m.GetBonds()]
    nb = len(bonds)

    def components(cut):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, (u, v, _) in enumerate(bonds):
            if k not in cut:
                parent[find(u)] = find(v)
        groups = {}
        for x in range(n):
            groups.setdefault(find(x), []).append(x)
        return [c for c in groups.values() if len(c) < n]

    one = [(i,) for i in range(nb)]
    if nb <= 90:
        two = [(i, j) for i in range(nb) for j in range(i + 1, nb)]
    else:
        ring = [i for i in range(nb) if bonds[i][2]]
        two = [(i, j) for a, i in enumerate(ring) for j in ring[a + 1:]]
    pieces = {}
    for cuts, share in ((one, 0.5), (two, 0.5)):
        if not cuts:
            continue
        w_cut = share / len(cuts)
        for cut in cuts:
            comps = components(set(cut))
            if not comps:
                continue
            for comp in comps:
                mass = round(sum(atom_mass[x] for x in comp), 5)
                pieces[mass] = pieces.get(mass, 0.0) + w_cut / len(comps)
    return pieces


def ions(pieces, mode):
    ks = (-1, 0, 1, 2) if mode == "pos" else (-2, -1, 0, 1)
    e = -EM if mode == "pos" else EM
    masses = np.array(list(pieces.keys()))
    weights = np.array(list(pieces.values()))
    mm = np.concatenate([masses + e + k * HM for k in ks])
    ww = np.concatenate([weights / len(ks)] * len(ks))
    order = np.argsort(mm)
    return mm[order], ww[order], np.concatenate([[0.0], np.cumsum(ww[order])])


def distinct_count(mm):
    if len(mm) == 0:
        return 0
    count, last = 1, mm[0]
    for x in mm[1:]:
        if x - last > TOL:
            count += 1
            last = x
    return count


def score_routes(routes, ion_sets):
    explained = total = ce_num = ce_den = 0.0
    for route, (qm, qs, _) in routes.items():
        mm, _, cum = ion_sets[route]
        lo = np.searchsorted(mm, qm - TOL)
        hi = np.searchsorted(mm, qm + TOL)
        explained += float((qs * (hi > lo)).sum())
        total += float(qs.sum())
        ce_num += float((qs * np.log(1e-4 + (cum[hi] - cum[lo]))).sum())
        ce_den += float(qs.sum())
    s1 = explained / total if total else 0.0
    ce = ce_num / ce_den if ce_den else -99.0
    return ce, s1


G = {}


def work(task):
    subset, k = task
    d = t57.SETS[subset][k]
    own = G["routes"][(subset, k)]
    partner = G["routes"][(subset, G["partner"][(subset, k)])]
    modes = sorted(set(own) | set(partner))
    p = d["P"]
    out = {name: np.zeros(p, np.float32) for name in ("CE", "S1", "CE_shuf", "S1_shuf", "NION")}
    cache = {}
    for i in range(p):
        smi = d["pool_smiles"][i]
        if smi not in cache:
            pieces = fragments(smi)
            cache[smi] = None if pieces is None else {m: ions(pieces, m) for m in modes}
        ion_sets = cache[smi]
        if ion_sets is None:
            out["CE"][i] = out["CE_shuf"][i] = -99.0
            continue
        out["CE"][i], out["S1"][i] = score_routes(own, ion_sets)
        out["CE_shuf"][i], out["S1_shuf"][i] = score_routes(partner, ion_sets)
        out["NION"][i] = sum(distinct_count(ion_sets[m][0]) for m in own)
    return (subset, d["ik"]), out


def load_routes():
    with open(os.path.join(C.BUILD, "evalq.pkl"), "rb") as f:
        evalq = pickle.load(f)
    spectra = {(q["set"], q["ik"]): q["spectra"] for q in evalq}
    routes, partner = {}, {}
    for subset in "AB":
        queries = t57.SETS[subset]
        n = len(queries)
        for k, d in enumerate(queries):
            routes[(subset, k)] = query_routes(spectra[(subset, d["ik"])])
        perm = np.random.default_rng(0).permutation(n)
        for j in range(n):
            partner[(subset, int(perm[j]))] = int(perm[(j - 1) % n])
    return routes, partner


def compute(limit):
    os.makedirs(A2, exist_ok=True)
    G["routes"], G["partner"] = load_routes()
    tasks = [(s, k) for s in "AB" for k in range(len(t57.SETS[s]))]
    if limit:
        tasks = tasks[:limit]
    total_candidates = sum(t57.SETS[s][k]["P"] for s, k in tasks)
    start = time.time()
    with mp.get_context("fork").Pool(WORKERS) as pool:
        results = pool.map(work, tasks, chunksize=1)
    seconds = time.time() - start
    print(f"queries {len(tasks)} candidates {total_candidates} seconds {seconds:.1f} ms_per_candidate {1000 * seconds / total_candidates:.2f} workers {WORKERS}")
    if not limit:
        with open(SCORES_PATH, "wb") as f:
            pickle.dump(dict(results), f)


def softmax_loss(base, extra, truth_index):
    z = base[None, :] + GRID[:, None] * extra[None, :]
    top = z.max(1)
    lse = top + np.log(np.exp(z - top[:, None]).sum(1))
    return lse - z[:, truth_index]


def fit_c(queries):
    total = np.zeros(len(GRID))
    for q in queries:
        total += softmax_loss(q["v1"], q["x"], q["t"])
    return float(GRID[int(np.argmin(total))])


def build_queries(subset, scores, combiner, net_scores):
    index = {key: i for i, key in enumerate(net_scores["keys"])}
    out = []
    for d in t57.SETS[subset]:
        key = (d["set"], d["ik"])
        nap = np.asarray(t57.nap(d), np.float64)
        sumw = float(d["W"].sum())
        net = np.asarray(net_scores["real"][index[key]], np.float64)
        v1 = combiner["alpha"] * nap / sumw + combiner["a"] * net
        out.append({"t": d["truth"], "nap": nap, "net": net, "v1": v1, "f": scores[key]})
    return out


def mrr(queries, score_fn):
    return np.array([t57.rr(score_fn(q), q["t"]) for q in queries])


def fmt_boot(diff, groups):
    mean, lo, hi, p = t57.cluster_boot(diff, groups)
    return mean, lo, hi, p


def report():
    import json
    with open(SCORES_PATH, "rb") as f:
        scores = pickle.load(f)
    with open(os.path.join(C.BUILD, "eval", "combiner.json")) as f:
        combiner = json.load(f)
    with open(os.path.join(C.BUILD, "eval", "netscores_k31.pkl"), "rb") as f:
        net_scores = pickle.load(f)
    data = {s: build_queries(s, scores, combiner, net_scores) for s in "AB"}
    lines = []
    for s in "AB":
        lines.append(f"n {s} {len(data[s])}")
    columns = {
        "random": lambda q: np.zeros(len(q["nap"])),
        "NAP": lambda q: q["nap"],
        "net": lambda q: q["net"],
        "v1": lambda q: q["v1"],
        "CE": lambda q: q["f"]["CE"].astype(np.float64),
        "S1": lambda q: q["f"]["S1"].astype(np.float64),
        "CE_shuf": lambda q: q["f"]["CE_shuf"].astype(np.float64),
        "S1_shuf": lambda q: q["f"]["S1_shuf"].astype(np.float64),
        "NION": lambda q: q["f"]["NION"].astype(np.float64),
    }
    rr_all = {s: {name: mrr(data[s], fn) for name, fn in columns.items()} for s in "AB"}
    lines.append("MRR x 100 (set, band: random NAP net v1 CE S1 CE_shuf S1_shuf NION)")
    lines.append("set band n " + " ".join(columns))
    for s in "AB":
        for label, keep in [("all", np.ones(len(data[s]), bool))] + [(t57.BANDS[b], t57.BAND[s] == b) for b in range(3)]:
            vals = " ".join(f"{100 * rr_all[s][name][keep].mean():.1f}" for name in columns)
            lines.append(f"{s} {label} {int(keep.sum())} {vals}")
    _, g = np.unique(t57.GROUPS["B"], return_inverse=True)
    fold = np.random.default_rng(2).integers(0, 5, g.max() + 1)[g]
    results = {}
    for name in SCORE_NAMES:
        for q_set in data.values():
            for q in q_set:
                q["x"] = q["f"][name].astype(np.float64)
        rr_b = np.zeros(len(data["B"]))
        chosen = []
        for k in range(5):
            c = fit_c([q for q, f in zip(data["B"], fold) if f != k])
            chosen.append(c)
            for i in np.flatnonzero(fold == k):
                q = data["B"][i]
                rr_b[i] = t57.rr(q["v1"] + c * q["x"], q["t"])
        c_all = fit_c(data["B"])
        rr_a = mrr(data["A"], lambda q: q["v1"] + c_all * q["x"])
        results[name] = {"B": rr_b, "A": rr_a, "folds": chosen, "c_all": c_all}
        lines.append(f"{name}: B fold c {chosen} c fitted on all B {c_all}")
        for s in "AB":
            diff = results[name][s] - rr_all[s]["v1"]
            groups = t57.GROUPS[s]
            cv = "B-CV" if s == "B" else "A (c from all B)"
            m, lo, hi, p = fmt_boot(diff, groups)
            lines.append(f"{name} {cv} v1f {100 * results[name][s].mean():.1f} v1 {100 * rr_all[s]['v1'].mean():.1f} v1f-v1 overall {m:+.2f} [{lo:+.2f}, {hi:+.2f}] p {p:.3f}")
            for b in range(3):
                keep = t57.BAND[s] == b
                bm, blo, bhi, bp = fmt_boot(diff[keep], [x for x, kk in zip(groups, keep) if kk])
                lines.append(f"{name} {cv} band {t57.BANDS[b]} n {int(keep.sum())} v1f-v1 {bm:+.2f} [{blo:+.2f}, {bhi:+.2f}] p {bp:.3f}")
    gain = {name: 100 * (results[name]["B"] - rr_all["B"]["v1"]).mean() for name in SCORE_NAMES}
    chosen_name = max(SCORE_NAMES, key=lambda n: gain[n])
    lines.append(f"chosen score (largest B-CV overall v1f-v1): {chosen_name}")
    failures = []
    for s in "AB":
        limit = 100 * rr_all[s]["random"].mean() + 3.0
        for control in (chosen_name + "_shuf", "NION"):
            value = 100 * rr_all[s][control].mean()
            lines.append(f"control {control} set {s} {value:.1f} limit {limit:.1f} {'ok' if value <= limit else 'FAIL'}")
            if value > limit:
                failures.append(f"{control} on {s} {value:.1f} > {limit:.1f}")
    diff_b = results[chosen_name]["B"] - rr_all["B"]["v1"]
    _, lo, _, _ = t57.cluster_boot(diff_b, t57.GROUPS["B"])
    weak = t57.BAND["B"] == 0
    weak_mean = 100 * diff_b[weak].mean()
    gain_ok = lo > 0 or weak_mean >= 2.0
    lines.append(f"gain check: B-CV lower bound {lo:+.2f}, weak band mean {weak_mean:+.2f} -> {'ok' if gain_ok else 'FAIL'}")
    if not gain_ok:
        failures.append(f"B-CV gain lower bound {lo:+.2f} and weak-band mean {weak_mean:+.2f}")
    a_mean = 100 * (results[chosen_name]["A"] - rr_all["A"]["v1"]).mean()
    lines.append(f"A v1f-v1 mean {a_mean:+.2f} -> {'ok' if a_mean >= 0 else 'FAIL'}")
    if a_mean < 0:
        failures.append(f"A mean {a_mean:+.2f} < 0")
    lines.append("F1 PASS" if not failures else "F1 FAIL " + "; ".join(failures))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.report:
        report()
    else:
        compute(args.limit)


if __name__ == "__main__":
    main()
