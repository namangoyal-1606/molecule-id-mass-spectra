import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import v_contract as C
from v_chem import bits_packed, exact_mass, fp, mol, taut_k14
from v_coconut import load_pool, pool_of

OPT = os.path.join(C.BUILD, "opt")
LIB_STRUCTS = os.path.join(OPT, "lib_structs.parquet")
POOL_V2 = os.path.join(OPT, "pool_v2.parquet")
QUERIES = os.path.join(OPT, "queries.pkl")
LOOKUPS = os.path.join(OPT, "lookups.pkl")
WORKERS = 10
EXTRA_NET_RUNS = ("k31", "k127", "klong31", "klong127")
RUN_DIRS = {
    "k31": os.path.join(C.RUNS, "k31"),
    "k127": os.path.join(C.RUNS, "k127"),
    "klong31": os.path.join(C.BUILD, "klong3b", "build", "runs", "klong31"),
    "klong127": os.path.join(C.BUILD, "klong3b", "build", "runs", "klong127"),
}
LOOKUP_MIN_M1 = 0.8
SKIP_WORKERS = 10


def neutral_mass(smiles):
    m = mol(smiles)
    if m is None or sum(a.GetFormalCharge() for a in m.GetAtoms()) != 0:
        return float("nan")
    return exact_mass(smiles)


def build_structs():
    import v_exclude

    os.makedirs(OPT, exist_ok=True)
    start = time.time()
    core = load_pool()
    counts = pd.read_csv(C.COCONUT_CSV, usecols=["standard_inchi_key"], low_memory=False)["standard_inchi_key"].dropna().str[:14].value_counts()
    core_count = np.array([int(counts.get(k, 1)) for k in core["k14"]], np.int64)
    core_keys = set(core["k14"].tolist())
    first_smiles, _ = v_exclude.train_molecules()
    keys = [k for k in first_smiles if k not in core_keys]
    with mp.get_context("fork").Pool(WORKERS) as pool:
        masses = np.array(pool.map(neutral_mass, [first_smiles[k] for k in keys], chunksize=2000))
    keep = np.isfinite(masses)
    keys = [k for k, ok in zip(keys, keep) if ok]
    masses = masses[keep]
    excl = np.load(C.EXCLUSION)
    excl_set, ban_set = set(excl["excl_k14"].tolist()), set(excl["ban_k14"].tolist())
    smiles = [first_smiles[k] for k in keys]
    order = np.argsort(masses, kind="mergesort")
    lib = pa.table({"smiles": [smiles[i] for i in order], "k14": [keys[i] for i in order], "mass": masses[order],
                    "excl": [keys[i] in excl_set for i in order], "ban": [keys[i] in ban_set for i in order]})
    pq.write_table(lib, LIB_STRUCTS)
    all_smiles = core["smi"] + [smiles[i] for i in order]
    all_k14 = core["k14"].tolist() + [keys[i] for i in order]
    all_mass = np.concatenate([core["mass"], masses[order]])
    all_count = np.concatenate([core_count, np.zeros(len(order), np.int64)])
    lib_only = np.concatenate([np.zeros(len(core["smi"]), bool), np.ones(len(order), bool)])
    sort = np.argsort(all_mass, kind="mergesort")
    pq.write_table(pa.table({"smiles": [all_smiles[i] for i in sort], "k14": [all_k14[i] for i in sort], "mass": all_mass[sort],
                             "count": all_count[sort], "lib_only": lib_only[sort]}), POOL_V2)
    print(f"core {len(core['smi'])} library_only {len(order)} excluded_of_those {int(lib['excl'].to_numpy().sum())} "
          f"count_max {core_count.max()} count_gt1 {(core_count > 1).mean():.3f} seconds {time.time() - start:.0f}")


def load_lib_structs():
    t = pq.read_table(LIB_STRUCTS)
    return {"smi": t.column("smiles").to_pylist(), "k14": np.array(t.column("k14").to_pylist(), dtype=object),
            "mass": t.column("mass").to_numpy().astype(np.float64), "excl": t.column("excl").to_numpy(zero_copy_only=False)}


def pool_counts():
    t = pq.read_table(POOL_V2, columns=["smiles", "count", "lib_only"])
    smi, cnt, lo = t.column("smiles").to_pylist(), t.column("count").to_numpy(), t.column("lib_only").to_numpy(zero_copy_only=False)
    return {s: int(c) for s, c, o in zip(smi, cnt, lo) if not o}


def pool_k14_map():
    t = pq.read_table(POOL_V2, columns=["smiles", "k14", "lib_only"])
    smi, k, lo = t.column("smiles").to_pylist(), t.column("k14").to_pylist(), t.column("lib_only").to_numpy(zero_copy_only=False)
    return {s: key for s, key, o in zip(smi, k, lo) if not o}


def fixed_bits(smiles):
    return bits_packed(smiles)


def build_queries():
    import t57_screen as t57
    from v_netinfer import NetScorer
    from v_spec import bin_query, dense_numpy

    start = time.time()
    count_of = pool_counts()
    lib = load_lib_structs()
    with open(C.EVALQ, "rb") as fh:
        evalq = {(e["set"], e["ik"]): e for e in pickle.load(fh)}
    scores = {}
    for run in EXTRA_NET_RUNS:
        with open(os.path.join(C.EVAL, f"netscores_{run}.pkl"), "rb") as fh:
            z = pickle.load(fh)
        scores[run] = {k: v for k, v in zip(z["keys"], z["real"])}
    queries, extra_smiles = [], set()
    for name in "AB":
        for d, band in zip(t57.SETS[name], t57.BAND[name]):
            idx = pool_of(lib, d["M"])
            ex = [lib["smi"][i] for i in idx]
            extra_smiles.update(ex)
            queries.append({"set": name, "ik": d["ik"], "scaffold": d["scaffold"], "truth": d["truth"], "band": int(band),
                            "M": d["M"], "P": d["P"], "nap": np.asarray(t57.nap(d), np.float64), "sumw": float(d["W"].sum()),
                            "W": d["W"], "tm_bits": np.stack([t["bits"] for t in d["tm"]]).astype(np.uint8),
                            "logc": np.log(np.array([count_of[s] for s in d["pool_smiles"]], np.float64)),
                            "nets": {r: np.asarray(scores[r][(d["set"], d["ik"])], np.float64) for r in EXTRA_NET_RUNS},
                            "ex_smi": ex, "ex_k14": [lib["k14"][i] for i in idx], "ex_excl": lib["excl"][idx].copy()})
    ordered = sorted(extra_smiles)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        packed = dict(zip(ordered, pool.map(fixed_bits, ordered, chunksize=200)))
    scorers = {r: NetScorer(RUN_DIRS[r]) for r in EXTRA_NET_RUNS}
    for q in queries:
        tm = np.unpackbits(q.pop("tm_bits"), axis=1)[:, :C.NBITS].astype(np.float64)
        W = q.pop("W")
        if q["ex_smi"]:
            bits = np.stack([packed[s] for s in q["ex_smi"]])
            cand = np.unpackbits(bits, axis=1)[:, :C.NBITS].astype(np.float64)
            inter = tm @ cand.T
            tan = inter / np.maximum(tm.sum(1)[:, None] + cand.sum(1)[None] - inter, 1.0)
            q["ex_nap"] = W @ (1.0 / (1.0 + np.exp(-C.NAP_SLOPE * (tan - C.NAP_MID))))
            e = evalq[(q["set"], q["ik"])]
            binned = bin_query(e["spectra"])
            q["ex_nets"] = {}
            for r, sc in scorers.items():
                q["ex_nets"][r] = (sc.score_x(dense_numpy(binned, q["M"], ce=bool(sc.cfg.get("ce", 0))), bits).astype(np.float64)
                                   if binned else np.zeros(len(bits)))
        else:
            q["ex_nap"] = np.zeros(0)
            q["ex_nets"] = {r: np.zeros(0) for r in scorers}
    os.makedirs(OPT, exist_ok=True)
    with open(QUERIES, "wb") as fh:
        pickle.dump(queries, fh, protocol=4)
    total = sum(len(q["ex_smi"]) for q in queries)
    kept = sum(int((~q["ex_excl"]).sum()) for q in queries)
    print(f"queries {len(queries)} extras_total {total} extras_after_exclusion {kept} seconds {time.time() - start:.0f}")


_LIB = None
_ITEMS = None
_EXCL = None


def per_query_skip(ik, truth_smiles):
    from rdkit import DataStructs

    truth_fp = fp(truth_smiles)
    truth_mass = exact_mass(truth_smiles)
    truth_taut = taut_k14(truth_smiles)

    def skip(route, k):
        lr = _LIB[route]
        if lr["k14"][k] in _EXCL or lr["k14"][k] == ik or DataStructs.TanimotoSimilarity(truth_fp, lr["fp"][k]) >= 0.9:
            return True
        smi = lr["smi"][k]
        return abs(exact_mass(smi) - truth_mass) < 1e-4 and truth_taut is not None and taut_k14(smi) == truth_taut

    return skip


def lookup_work(i):
    from v_pipeline import query_routes, templates

    query, truth_smiles, ik = _ITEMS[i]
    M, routes = query_routes(query["spectra"])
    truth_taut = taut_k14(truth_smiles)
    out = {}
    for scenario, skip in (("E", per_query_skip(ik, truth_smiles)), ("U", None)):
        cands = {}
        for route, (q, p) in routes.items():
            for t in templates(route, q, p, _LIB[route], skip):
                if M is None or abs(t["mass"] - M) > C.LOOKUP_TOL_DA or t["m1"] < LOOKUP_MIN_M1:
                    continue
                is_truth = t["k14"] == ik or (truth_taut is not None and taut_k14(t["smi"]) == truth_taut)
                cands.setdefault(route, []).append({"k14": t["k14"], "smi": t["smi"], "m1": t["m1"], "mass": t["mass"],
                                                    "peaks": t["peaks"], "is_truth": is_truth})
        out[scenario] = cands
    return out


def build_lookups():
    global _LIB, _ITEMS, _EXCL
    import t57_screen as t57
    from v_library import load_or_build

    start = time.time()
    _LIB = load_or_build("sub", range(21))
    _EXCL = set(np.load(C.EXCLUSION)["excl_k14"].tolist())
    with open(C.EVALQ, "rb") as fh:
        evalq = {(e["set"], e["ik"]): e for e in pickle.load(fh)}
    items = []
    for name in "AB":
        for d in t57.SETS[name]:
            items.append((evalq[(d["set"], d["ik"])], d["smiles"], d["ik"]))
    _ITEMS = items
    with mp.get_context("fork").Pool(SKIP_WORKERS) as pool:
        found = pool.map(lookup_work, range(len(items)), chunksize=1)
    with open(LOOKUPS, "wb") as fh:
        pickle.dump(found, fh, protocol=4)
    print(f"lookups {len(found)} seconds {time.time() - start:.0f}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    {"structs": build_structs, "queries": build_queries, "lookups": build_lookups}[sys.argv[1]]()
