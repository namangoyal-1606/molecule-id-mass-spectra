import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
from rdkit import RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v_contract as C
import w_formula as WF
import w_frag as WG

RDLogger.DisableLog("rdApp.*")
FX = os.path.join(C.ROOT, "data", "work", "fx")
TOPPEAKS = 50
PPM_TOL = 10e-6
ABS_TOL = 0.002
SAMPLE = 150
WORKERS = 4
G = {}


def init():
    with open(os.path.join(FX, "cands.pkl"), "rb") as fh:
        G["cands"] = pickle.load(fh)
    with open(os.path.join(FX, "base.pkl"), "rb") as fh:
        G["base"] = pickle.load(fh)
    with open(C.EVALQ, "rb") as fh:
        ev = pickle.load(fh)
    G["routes"] = [WG.query_routes(e["spectra"]) for e in ev]
    sets = np.array([e["set"] for e in ev])
    partner = np.zeros(len(ev), int)
    for s in "AB":
        idx = np.flatnonzero(sets == s)
        perm = np.random.default_rng(0).permutation(len(idx))
        for j in range(len(idx)):
            partner[idx[perm[j]]] = idx[perm[(j - 1) % len(idx)]]
    G["partner"] = partner


def top_peaks(routes):
    out = []
    for route, (qm, qs, _) in routes.items():
        o = np.argsort(-qs, kind="stable")[:TOPPEAKS]
        out.append((route == "neg", qm[o], qs[o]))
    return out


def explained_share(peaks, table):
    mass = table[0]
    num = den = 0.0
    for negative, mz, qs in peaks:
        den += float(qs.sum())
        if len(mass) == 0 or len(mz) == 0:
            continue
        q = mz + WF.PROTON if negative else mz - WF.PROTON
        tol = np.maximum(PPM_TOL * q, ABS_TOL)
        j = np.searchsorted(mass, q)
        left = np.clip(j - 1, 0, len(mass) - 1)
        right = np.clip(j, 0, len(mass) - 1)
        d = np.minimum(np.abs(q - mass[left]), np.abs(q - mass[right]))
        num += float(qs[d <= tol].sum())
    return num / den if den > 0 else 0.0


def formula_of(smi):
    c = WF.counts_of_smiles(smi)
    return None if c is None else tuple(int(v) for v in c)


def fa_query(i):
    t0 = time.time()
    cd = G["cands"][i]
    smis = cd["c_smi"] + cd["p_smi"]
    own = top_peaks(G["routes"][i])
    other = top_peaks(G["routes"][G["partner"][i]])
    forms = [formula_of(s) for s in smis]
    n = len(smis)
    fa = np.zeros(n, np.float32)
    fs = np.zeros(n, np.float32)
    nsub = np.zeros(n, np.float32)
    valid = np.zeros(n, bool)
    done = {}
    for k, f in enumerate(forms):
        if f is None:
            continue
        if f not in done:
            table = WF.subform_table(np.array(f, np.int64))
            done[f] = (explained_share(own, table), explained_share(other, table), float(np.log1p(len(table[0]))), len(table[0]) > 0)
        fa[k], fs[k], nsub[k], valid[k] = done[f]
    return i, dict(fa=fa, fa_shuf=fs, nsub=nsub, valid=valid, forms=forms, seconds=time.time() - t0, n=n, nc=len(cd["c_smi"]))


def peak_matrices(ion_sets, routes, modes_own):
    cols_L, cols_X, cols_q = [], [], []
    for route, (qm, qs, _) in routes.items():
        lo_h = []
        for ions in ion_sets:
            mm, _, cum = ions[route]
            lo = np.searchsorted(mm, qm - WG.TOL)
            hi = np.searchsorted(mm, qm + WG.TOL)
            lo_h.append((hi > lo, np.log(1e-4 + (cum[hi] - cum[lo]))))
        cols_X.append(np.stack([a for a, _ in lo_h]) if lo_h else np.zeros((0, len(qm)), bool))
        cols_L.append(np.stack([b for _, b in lo_h]) if lo_h else np.zeros((0, len(qm))))
        cols_q.append(qs)
    if not cols_q:
        return np.zeros((len(ion_sets), 0)), np.zeros((len(ion_sets), 0), bool), np.zeros(0)
    return np.hstack(cols_L), np.hstack(cols_X), np.concatenate(cols_q)


def fb_values(L, X, qs, sample_rows, score_rows):
    if L.shape[1] == 0 or len(sample_rows) == 0:
        return np.zeros(len(score_rows)), np.zeros(len(score_rows))
    f = X[sample_rows].mean(0)
    idf = np.where(f > 0, -np.log(np.maximum(f, 1e-12)), 0.0)
    w = qs * idf
    den = w.sum()
    plain = (L[score_rows] * qs).sum(1) / qs.sum()
    if den <= 1e-12:
        return np.zeros(len(score_rows)), plain
    return (L[score_rows] * w).sum(1) / den, plain


def fb_query(i):
    t0 = time.time()
    cd, b = G["cands"][i], G["base"][i]
    smis = cd["c_smi"] + cd["p_smi"]
    nc = len(cd["c_smi"])
    own = G["routes"][i]
    other = G["routes"][G["partner"][i]]
    modes = sorted(set(own) | set(other))
    rng = np.random.default_rng(i)
    top = np.asarray(b["top"], int)
    gmap = np.concatenate([np.arange(nc), nc + np.asarray(b["idx"], int)])
    top_g = gmap[top]
    sample = np.sort(rng.choice(len(smis), min(SAMPLE, len(smis)), replace=False)) if len(smis) else np.zeros(0, int)
    need = sorted(set(range(nc)) | set(top_g.tolist()) | set(sample.tolist()))
    pos = {g: k for k, g in enumerate(need)}
    ion_sets, nion = [], np.zeros(len(need))
    keep = np.ones(len(need), bool)
    cache = {}
    for k, g in enumerate(need):
        smi = smis[g]
        if smi not in cache:
            pieces = WG.fragments(smi)
            cache[smi] = None if pieces is None else {m: WG.ions(pieces, m) for m in modes}
        ions = cache[smi]
        if ions is None:
            keep[k] = False
            ion_sets.append({m: (np.zeros(0), np.zeros(0), np.zeros(1)) for m in modes})
        else:
            ion_sets.append(ions)
            nion[k] = sum(WG.distinct_count(ions[m][0]) for m in own)
    res = {}
    for name, routes in (("own", own), ("shuf", other)):
        L, X, qs = peak_matrices(ion_sets, routes, modes)
        c_rows = np.arange(nc)
        s1 = c_rows
        fb1, ce1 = fb_values(L, X, qs, s1, c_rows)
        s2 = np.array([pos[g] for g in sample], int)
        t_rows = np.array([pos[g] for g in top_g], int)
        fb2, ce2 = fb_values(L, X, qs, s2, t_rows)
        res[name] = dict(fb1=fb1, ce1=ce1, fb2=fb2, ce2=ce2)
    t_rows = np.array([pos[g] for g in top_g], int)
    res["nion1"] = nion[:nc]
    res["nion2"] = nion[t_rows]
    res["ok1"] = keep[:nc]
    res["ok2"] = keep[t_rows]
    res["top_g"] = top_g
    res["seconds"] = time.time() - t0
    res["n_frag"] = len(cache)
    return i, res


def run(fn, tasks, name, limit):
    start = time.time()
    with mp.get_context("fork").Pool(WORKERS) as pool:
        res = pool.map(fn, tasks, chunksize=1)
    wall = time.time() - start
    return dict(res), wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fa", "fb"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    init()
    tasks = list(range(len(G["cands"])))
    if args.limit:
        tasks = tasks[::max(1, len(tasks) // args.limit)][:args.limit]
    fn = fa_query if args.mode == "fa" else fb_query
    res, wall = run(fn, tasks, args.mode, args.limit)
    if args.mode == "fa":
        cand = sum(r["n"] for r in res.values())
    else:
        cand = sum(r["n_frag"] for r in res.values())
    print(f"{args.mode} queries {len(tasks)} candidates {cand} wall_s {wall:.1f} ms_per_candidate_4workers {1000 * wall / cand:.3f}")
    if not args.limit:
        with open(os.path.join(FX, f"feat_{args.mode}.pkl"), "wb") as fh:
            pickle.dump(dict(res=res, wall=wall, cand=cand), fh, protocol=4)


if __name__ == "__main__":
    main()
