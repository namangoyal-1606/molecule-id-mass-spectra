import multiprocessing as mp
import os
import pickle
import time

import numpy as np
import pyarrow.parquet as pq

from v_chem import bits_packed, exact_mass, fp
from v_coconut import load_pool, pad_nearest, pool_of
from v_contract import (FILLER, FIXTURES, K_KEEP, LOOKUP_DEFAULT, MIN_PEAKS, N_OUT, NA_ADDUCT, NA_SHIFT, NEG_SHIFT, PAD_N,
                        POS_SHIFT, PROTON, SHIFT, n_of)
from v_rank import assemble, combine, lookup_pick, nap_scores, order_pool
from v_spec import m1, m1_peaks, merge, prep, window_idx

_CTX = None
_Q = None
_SKIPS = None
_DEADLINE = None


def parse_test(path):
    columns = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    table = pq.read_table(path, columns=columns)
    data = [table.column(c).to_pylist() for c in columns]
    grouped = {}
    for molecule_id, adduct, precursor_mz, mzs, ints, ce in zip(*data):
        grouped.setdefault(molecule_id, []).append(dict(
            adduct=adduct,
            precursor_mz=float(precursor_mz),
            mzs=np.asarray(mzs or [], np.float64),
            ints=np.asarray(ints or [], np.float64),
            ce=list(ce or []),
        ))
    return [dict(molecule_id=k, spectra=v) for k, v in grouped.items()]


def query_routes(spectra):
    masses, pos, neg, na = [], [], [], []
    for s in spectra:
        adduct, p = s["adduct"], float(s["precursor_mz"])
        if adduct in SHIFT:
            masses.append((p - SHIFT[adduct]) / n_of(adduct))
        if adduct in POS_SHIFT:
            pm = p - POS_SHIFT[adduct]
            bucket, axis_value = pos, pm
        elif adduct in NEG_SHIFT:
            pm = p - NEG_SHIFT[adduct]
            bucket, axis_value = neg, pm + PROTON
        elif adduct == NA_ADDUCT:
            pm = p
            bucket, axis_value = na, p - NA_SHIFT
        else:
            continue
        mz, sqrt_it = prep(s["mzs"], s["ints"], pm)
        if len(mz) >= MIN_PEAKS:
            bucket.append((mz, sqrt_it, axis_value))
    M = float(np.median(masses)) if masses else None
    routes = {
        name: (merge([(x[0], x[1]) for x in found]), float(np.median([x[2] for x in found])))
        for name, found in (("pos", pos), ("neg", neg), ("na", na))
        if found
    }
    return M, routes


def templates(route, q, p, lr, skip=None, keep=K_KEEP):
    cand = window_idx(lr["axis"], p)
    if skip:
        cand = [k for k in cand if not skip(route, k)]
    if not cand:
        return []
    scores = np.array([m1(q, p, lr["spec"][k], lr["axis"][k]) for k in cand])
    out = []
    for r in np.argsort(-scores):
        if scores[r] <= 0 or len(out) >= keep:
            break
        k = cand[r]
        out.append(dict(route=route, idx=k, k14=lr["k14"][k], smi=lr["smi"][k], m1=float(scores[r]),
                        mass=float(lr["mass"][k]), fp=lr["fp"][k],
                        peaks=m1_peaks(q, p, lr["spec"][k], lr["axis"][k])))
    return out


def make_ctx(lib, pool, lookup=None, net=None, comb=None, taut=True, median_M=400.0, tier=None):
    return dict(lib=lib, pool=pool, lookup=dict(LOOKUP_DEFAULT) if lookup is None else lookup, net=net, comb=comb,
                taut=taut, median_M=median_M, tier=tier)


def _pad_entries(pool, Mx, pidx):
    pad = pad_nearest(pool, Mx, PAD_N, set(pool["k14"][pidx]))
    return [(pool["smi"][j], pool["k14"][j]) for j in pad]


def rank_query(query, ctx, skip=None):
    t0 = time.time()
    pool = ctx["pool"]
    M, routes = query_routes(query["spectra"])
    Mx = M if M is not None else ctx["median_M"]
    pidx = pool_of(pool, M) if M is not None else np.zeros(0, int)
    psmi = [pool["smi"][i] for i in pidx]
    pfps = [fp(s) for s in psmi]
    tops = {r: templates(r, qq, p, ctx["lib"][r], skip) for r, (qq, p) in routes.items()}
    nap, sumw = nap_scores(tops, pfps)
    scores, used, err = nap, "v0", None
    comb = ctx["comb"]
    if ctx["net"] is not None and comb and comb.get("variant") in ("v1", "v2") and len(pidx) > 0:
        try:
            packed = np.stack([bits_packed(s) for s in psmi])
            net_scores = ctx["net"].score(query["spectra"], Mx, packed)
            pop = np.log(np.maximum(pool["count"][pidx], 1)) if "count" in pool else None
            scores = combine(nap, sumw, net_scores, comb, pop)
            used = comb["variant"]
        except Exception as e:
            scores, used, err = nap, "v0", repr(e)
    order = order_pool(scores, pool["mass"][pidx], Mx)
    looks = lookup_pick(tops, M, ctx["lookup"])
    ranked = [(psmi[i], pool["k14"][pidx[i]]) for i in order]
    tier_info = None
    tier = ctx.get("tier")
    if tier is not None and ctx["net"] is not None and comb and comb.get("variant") in ("v1", "v2") and M is not None and err is None:
        try:
            merged = tier.merge(M, tops, sumw, comb, ctx["net"], query["spectra"], Mx, scores, pool["mass"][pidx], psmi, pool["k14"][pidx])
            if merged is not None:
                ranked, in_top, n_tier, frag = merged
                tier_info = dict(in_top25=in_top, scored=n_tier, frag=frag)
        except Exception as e:
            ranked = [(psmi[i], pool["k14"][pidx[i]]) for i in order]
            tier_info = dict(error=repr(e))
    smiles = assemble([(t["smi"], t["k14"]) for t in looks], ranked, _pad_entries(pool, Mx, pidx), N_OUT, ctx["taut"])
    info = dict(M=M, pool=len(pidx), routes=sorted(routes), n_templates=sum(len(v) for v in tops.values()),
                lookups=len(looks), variant_used=used, seconds=time.time() - t0, error=err, tier=tier_info)
    return dict(molecule_id=query["molecule_id"], smiles=smiles, info=info)


def fallback(query, ctx, reason):
    t0 = time.time()
    pool = ctx["pool"]
    M, routes = query_routes(query["spectra"])
    if M is None:
        Mx = ctx["median_M"]
        pidx = np.zeros(0, int)
    else:
        Mx = M
        pidx = pool_of(pool, M)
    order = order_pool(np.zeros(len(pidx)), pool["mass"][pidx], Mx)
    ranked = [(pool["smi"][pidx[i]], pool["k14"][pidx[i]]) for i in order]
    smiles = assemble([], ranked, _pad_entries(pool, Mx, pidx), N_OUT, False)
    info = dict(M=M, pool=len(pidx), routes=sorted(routes), n_templates=0, lookups=0, variant_used="fallback",
                seconds=time.time() - t0, error=reason)
    return dict(molecule_id=query["molecule_id"], smiles=smiles, info=info)


def _work(i):
    query = _Q[i]
    try:
        if _DEADLINE is not None and time.time() > _DEADLINE:
            return fallback(query, _CTX, "deadline")
        try:
            return rank_query(query, _CTX, _SKIPS[i] if _SKIPS else None)
        except Exception as e:
            return fallback(query, _CTX, repr(e))
    except Exception as e:
        info = dict(M=None, pool=0, routes=[], n_templates=0, lookups=0, variant_used="fallback", seconds=0.0, error=repr(e))
        return dict(molecule_id=query["molecule_id"], smiles=list(FILLER[:N_OUT]), info=info)


def run(queries, ctx, workers=1, deadline=None, skips=None):
    global _CTX, _Q, _SKIPS, _DEADLINE
    _CTX, _Q, _SKIPS, _DEADLINE = ctx, queries, skips, deadline
    n = len(queries)
    if workers <= 1:
        return [_work(i) for i in range(n)]
    with mp.get_context("fork").Pool(workers) as p:
        return p.map(_work, range(n), chunksize=1)


def _fixture_library(path):
    with open(path, "rb") as fh:
        lib = pickle.load(fh)
    try:
        from v_library import attach_fps
    except ImportError:
        for route in ("pos", "neg", "na"):
            lib[route]["fp"] = [fp(s) for s in lib[route]["smi"]]
    else:
        attach_fps(lib)
    return lib


def _selftest():
    base = os.path.join(FIXTURES, "pipe")
    lib = _fixture_library(os.path.join(base, "library_fix.pkl"))
    pool = load_pool(os.path.join(base, "pool_fix.parquet"))
    queries = parse_test(os.path.join(base, "test_fix.parquet"))
    assert [q["molecule_id"] for q in queries] == ["m_fix00", "m_fix01", "m_fix02"]
    ctx = make_ctx(lib, pool)
    results = run(queries, ctx)
    first, last = results[0], results[2]
    M0 = exact_mass("CCCCCCO")
    assert abs(first["info"]["M"] - M0) < 1e-6, first["info"]
    assert first["info"]["routes"] == ["neg", "pos"], first["info"]
    assert first["smiles"][0] == "CCCCCCO" and first["info"]["lookups"] == 1, (first["smiles"][:3], first["info"])
    assert last["info"]["routes"] == [] and last["info"]["n_templates"] == 0 and len(last["smiles"]) == 25, last["info"]
    for r in results:
        assert len(r["smiles"]) == 25 and len(set(r["smiles"])) == 25, r["info"]
        assert r["info"]["error"] is None and r["info"]["variant_used"] == "v0", r["info"]
    parallel = run(queries, ctx, workers=2)
    assert [r["smiles"] for r in parallel] == [r["smiles"] for r in results]
    late = run(queries, ctx, deadline=time.time() - 1)
    assert [r["info"]["variant_used"] for r in late] == ["fallback"] * 3
    assert all(len(set(r["smiles"])) == 25 for r in late)
    print("v_pipeline selftest ok")


if __name__ == "__main__":
    _selftest()
