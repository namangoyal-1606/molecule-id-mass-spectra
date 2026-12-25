import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import v_contract as C
from pq_index import PQ, PubChemIndex
from v_chem import bits_packed
from v_coconut import load_pool
from v_netinfer import NetScorer

OUT = os.path.join(os.path.dirname(PQ), "pq3", "prep3.pkl")
PREP = os.path.join(PQ, "prep.pkl")
ASSET_POOL = os.path.join(C.BUILD, "kaggle_assets_v2", "coconut_pool.parquet")
RUN_DIRS = {
    "k31": os.path.join(C.RUNS, "k31"),
    "k127": os.path.join(C.RUNS, "k127"),
    "klong31": os.path.join(C.BUILD, "klong3b", "build", "runs", "klong31"),
    "klong127": os.path.join(C.BUILD, "klong3b", "build", "runs", "klong127"),
}
RATIOS = (0.0, 0.25, 0.5, 0.75, 1.0)
K = 1000
WORKERS = int(os.environ.get("PQ3_WORKERS", "6"))
G = {}


def init():
    with open(C.SCREEN_CACHE, "rb") as fh:
        G["cache"] = pickle.load(fh)["cache"]
    with open(C.EVALQ, "rb") as fh:
        G["evalq"] = {(e["set"], e["ik"]): e for e in pickle.load(fh)}
    with open(PREP, "rb") as fh:
        G["prep"] = pickle.load(fh)
    G["pool"] = load_pool(ASSET_POOL)
    G["cbits"] = np.load(C.COCONUT_BITS, mmap_mode="r")
    G["ix"] = PubChemIndex()
    G["coco_keys"] = set(k.encode() for k in G["pool"]["k14"])
    G["nets"] = None


def work(i):
    if G["nets"] is None:
        G["nets"] = {r: NetScorer(p) for r, p in RUN_DIRS.items()}
    d = G["cache"][i]
    r = G["prep"][i]
    e = G["evalq"][(d["set"], d["ik"])]
    pool, ix = G["pool"], G["ix"]
    M = d["M"]
    c = M - C.OFFSET_DA
    lo, hi = np.searchsorted(pool["mass"], [c - 10e-6 * c, c + 10e-6 * c])
    cidx = np.arange(int(lo), int(hi))
    assert len(cidx) == len(r["c_mass"])
    a, b = ix.window(M, 10.0)
    pk = np.asarray(ix.k14[a:b])
    keep = np.array([k not in G["coco_keys"] for k in pk], bool) if len(pk) else np.zeros(0, bool)
    pidx = np.arange(a, b)[keep]
    assert len(pidx) == len(r["p_mass"])
    assert len(set(pk[keep].tolist())) == len(pidx)
    lp = np.log1p(np.asarray(ix.npat[a:b])[keep].astype(np.float64))
    ls = np.log1p(np.asarray(ix.nsid[a:b])[keep].astype(np.float64))
    union = set()
    for ratio in RATIOS:
        sel = ratio * lp + (1 - ratio) * ls
        union.update(np.argsort(-sel, kind="stable")[:K].tolist())
    union = np.array(sorted(union), np.int64)
    smi = ix.smiles(pidx[union])
    pbits = np.stack([bits_packed(s) for s in smi]) if smi else np.zeros((0, C.NBYTES), np.uint8)
    cbits = np.asarray(G["cbits"][cidx]) if len(cidx) else np.zeros((0, C.NBYTES), np.uint8)
    from v_spec import bin_query, dense_numpy
    binned = bin_query(e["spectra"])
    c_nets, p_nets = {}, {}
    for name, sc in G["nets"].items():
        if binned:
            x = dense_numpy(binned, M, ce=bool(sc.cfg.get("ce", 0)))
            c_nets[name] = sc.score_x(x, cbits).astype(np.float64)
            p_nets[name] = sc.score_x(x, pbits).astype(np.float64)
        else:
            c_nets[name] = np.zeros(len(cbits))
            p_nets[name] = np.zeros(len(pbits))
    if len(cidx):
        assert np.allclose(c_nets["k31"], r["c_net"], atol=1e-4), (i, np.abs(c_nets["k31"] - r["c_net"]).max())
    if len(union):
        assert np.allclose(p_nets["k31"], r["p_net"][union], atol=1e-4), (i, np.abs(p_nets["k31"] - r["p_net"][union]).max())
    pt = int(np.flatnonzero(union == r["p_truth"])[0]) if r["p_truth"] >= 0 and r["p_truth"] in set(union.tolist()) else -1
    return dict(set=r["set"], ik=r["ik"], scaffold=r["scaffold"], center=r["center"], best_tan=r["best_tan"], sumw=r["sumw"],
                c_mass=r["c_mass"], c_nap=r["c_nap"], c_net=np.mean([c_nets[k] for k in RUN_DIRS], 0), c_net1=c_nets["k31"],
                c_cnt=pool["count"][cidx].astype(np.float64), c_truth=r["c_truth"],
                p_mass=r["p_mass"][union], p_nap=r["p_nap"][union], p_net=np.mean([p_nets[k] for k in RUN_DIRS], 0) if len(union) else np.zeros(0),
                p_npat=r["p_npat"][union], p_nsid=r["p_nsid"][union], p_truth=pt, p_truth_full=r["p_truth"], n_window=len(pidx))


def main():
    start = time.time()
    init()
    n = len(G["cache"])
    with mp.get_context("fork").Pool(WORKERS) as p:
        res = p.map(work, range(n), chunksize=1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    print(f"queries {len(res)} seconds {time.time() - start:.0f}")


if __name__ == "__main__":
    main()
