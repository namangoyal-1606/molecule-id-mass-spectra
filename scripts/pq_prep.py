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
from v_spec import bin_query, dense_numpy

OUT = os.path.join(PQ, "prep.pkl")
WORKERS = 10
K_PER_ROUTE = 10
G = {}


def init():
    with open(C.SCREEN_CACHE, "rb") as fh:
        G["cache"] = pickle.load(fh)["cache"]
    with open(C.EVALQ, "rb") as fh:
        G["evalq"] = {(e["set"], e["ik"]): e for e in pickle.load(fh)}
    G["pool"] = load_pool()
    G["cbits"] = np.load(C.COCONUT_BITS, mmap_mode="r")
    G["ix"] = PubChemIndex()
    G["coco_keys"] = set(k.encode() for k in G["pool"]["k14"])
    G["net"] = None


def nap_of(templates, cand_bits):
    if not templates:
        return np.zeros(len(cand_bits)), 0.0, np.zeros(0)
    tb = np.unpackbits(np.stack([t[0] for t in templates]), axis=1)[:, :C.NBITS].astype(np.float32)
    w = np.array([t[1] for t in templates], np.float64)
    cb = np.unpackbits(cand_bits, axis=1)[:, :C.NBITS].astype(np.float32)
    inter = tb @ cb.T
    tan = inter / np.maximum(tb.sum(1)[:, None] + cb.sum(1)[None] - inter, 1.0)
    return tan, w, tb


def work(i):
    if G["net"] is None:
        G["net"] = NetScorer(os.path.join(C.RUNS, "k31"))
    d = G["cache"][i]
    pool, ix = G["pool"], G["ix"]
    e = G["evalq"][(d["set"], d["ik"])]
    M = d["M"]
    t = {}
    t0 = time.time()
    c = M - C.OFFSET_DA
    lo10, hi10 = np.searchsorted(pool["mass"], [c - 10e-6 * c, c + 10e-6 * c])
    cidx = np.arange(int(lo10), int(hi10))
    a, b = ix.window(M, 10.0)
    pidx = np.arange(a, b)
    pk = np.asarray(ix.k14[a:b])
    keep = np.array([k not in G["coco_keys"] for k in pk], bool) if len(pk) else np.zeros(0, bool)
    pidx = pidx[keep]
    pk = pk[keep]
    pmass = np.asarray(ix.mass[a:b])[keep]
    npat = np.asarray(ix.npat[a:b])[keep]
    nsid = np.asarray(ix.nsid[a:b])[keep]
    t["window"] = time.time() - t0
    t0 = time.time()
    psmi = ix.smiles(pidx)
    t["read"] = time.time() - t0
    t0 = time.time()
    pbits = np.stack([bits_packed(s) for s in psmi]) if psmi else np.zeros((0, C.NBYTES), np.uint8)
    t["bits"] = time.time() - t0
    cbits = np.asarray(G["cbits"][cidx]) if len(cidx) else np.zeros((0, C.NBYTES), np.uint8)
    allbits = np.concatenate([cbits, pbits])
    truth_bits = bits_packed(d["smiles"])
    templates = []
    t0 = time.time()
    for rt in ("pos", "neg", "na"):
        R = d["routes"].get(rt)
        if R is None:
            continue
        got = []
        for k in range(len(R["m1"])):
            if len(got) >= K_PER_ROUTE:
                break
            if R["m1"][k] <= 0:
                continue
            if len(allbits):
                tan, _, _ = nap_of([(R["bits"][k], 1.0)], allbits)
                if tan.max() >= 0.9:
                    continue
            got.append((R["bits"][k], float(R["m1"][k])))
        templates += got
    if templates and len(allbits):
        tan, w, tb = nap_of(templates, allbits)
        sig = 1.0 / (1.0 + np.exp(-C.NAP_SLOPE * (tan - C.NAP_MID)))
        nap = w @ sig
        sumw = float(w.sum())
        tt = nap_of(templates, truth_bits[None])[0][:, 0]
        best_tan = float(tt.max())
    else:
        nap = np.zeros(len(allbits))
        sumw = 0.0
        tt = nap_of(templates, truth_bits[None])[0][:, 0] if templates else np.zeros(1)
        best_tan = float(tt.max()) if templates else 0.0
    t["nap"] = time.time() - t0
    t0 = time.time()
    net = G["net"].score(e["spectra"], M, allbits).astype(np.float64) if len(allbits) else np.zeros(0)
    t["net"] = time.time() - t0
    nc = len(cidx)
    cmass = pool["mass"][cidx]
    ck = pool["k14"][cidx]
    ct = [j for j, k in enumerate(ck) if k == d["ik"]]
    pt = [j for j, k in enumerate(pk) if k.decode() == d["ik"]]
    full = np.asarray(ix.k14[a:b])
    hit = np.flatnonzero(full == d["ik"].encode())
    t_pc_err = float((ix.mass[a + hit[0]] - c) / c * 1e6) if len(hit) else None
    t_c_err = float((cmass[ct[0]] - c) / c * 1e6) if ct else None
    a5, b5 = ix.window(M, 5.0)
    return dict(set=d["set"], ik=d["ik"], scaffold=d["scaffold"], M=M, best_tan=best_tan, n_templates=len(templates),
                sumw=sumw, c_mass=cmass, c_nap=nap[:nc], c_net=net[:nc], c_truth=ct[0] if ct else -1,
                p_mass=pmass, p_nap=nap[nc:], p_net=net[nc:], p_npat=npat, p_nsid=nsid, p_truth=pt[0] if pt else -1,
                center=c, times=t, n_pc_full_10=b - a, n_pc_full_5=b5 - a5, t_pc_err=t_pc_err, t_c_err=t_c_err)


def main():
    start = time.time()
    init()
    n = len(G["cache"])
    with mp.get_context("fork").Pool(WORKERS) as p:
        res = p.map(work, range(n), chunksize=1)
    with open(OUT, "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    print(f"queries {len(res)} seconds {time.time() - start:.0f}")


if __name__ == "__main__":
    main()
