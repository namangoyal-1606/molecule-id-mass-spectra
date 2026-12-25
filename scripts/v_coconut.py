import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from v_chem import bits_packed, fp
from v_contract import COCONUT_BITS, COCONUT_CSV, COCONUT_POOL, FPCHECK, OFFSET_DA, PPM, ensure_dirs, load_json, save_json


def load_pool(path=COCONUT_POOL, library_pool=False):
    names = pq.read_schema(path).names
    extra = [c for c in ("count", "lib_only") if c in names]
    t = pq.read_table(path, columns=["smiles", "k14", "mass"] + extra)
    pool = {"smi": t.column("smiles").to_pylist(), "k14": np.array(t.column("k14").to_pylist(), dtype=object),
            "mass": t.column("mass").to_numpy().astype(np.float64)}
    if extra:
        pool["count"] = t.column("count").to_numpy().astype(np.int64)
        pool["lib_only"] = t.column("lib_only").to_numpy(zero_copy_only=False).astype(bool)
        if not library_pool:
            keep = np.flatnonzero(~pool["lib_only"])
            pool = {"smi": [pool["smi"][i] for i in keep], "k14": pool["k14"][keep], "mass": pool["mass"][keep],
                    "count": pool["count"][keep], "lib_only": pool["lib_only"][keep]}
    return pool


def pool_of(pool, M, ppm=PPM, offset=OFFSET_DA):
    c = M - offset
    a, b = np.searchsorted(pool["mass"], [c - ppm * 1e-6 * c, c + ppm * 1e-6 * c])
    return np.arange(int(a), int(b))


def pad_nearest(pool, M, n, skip_k14):
    i = int(np.searchsorted(pool["mass"], M))
    lo = max(0, i - n - len(skip_k14) - 50)
    hi = min(len(pool["mass"]), i + n + len(skip_k14) + 50)
    idx = np.arange(lo, hi)
    idx = idx[np.argsort(np.abs(pool["mass"][idx] - M), kind="stable")]
    out = []
    for j in idx:
        if pool["k14"][j] in skip_k14:
            continue
        out.append(int(j))
        if len(out) == n:
            break
    return out


def build():
    ensure_dirs()
    t0 = time.time()
    co = pd.read_csv(COCONUT_CSV, usecols=["canonical_smiles", "standard_inchi_key", "exact_molecular_weight", "formal_charge"], low_memory=False)
    co["k14"] = co["standard_inchi_key"].str[:14]
    nt = co[co["formal_charge"] == 0].drop_duplicates("k14").sort_values("exact_molecular_weight", kind="mergesort")
    smi = [str(x) for x in nt["canonical_smiles"]]
    k14 = [str(x) for x in nt["k14"]]
    mass = nt["exact_molecular_weight"].to_numpy(np.float64)
    del co, nt
    pq.write_table(pa.table({"smiles": smi, "k14": k14, "mass": mass}), COCONUT_POOL)
    with mp.get_context("fork").Pool(10) as p:
        bits = np.stack(p.map(bits_packed, smi, chunksize=2000))
    np.save(COCONUT_BITS, bits)
    pick = np.linspace(0, len(smi) - 1, 20).astype(int)
    save_json(FPCHECK, {"smiles": [smi[i] for i in pick], "onbits": [sorted(int(b) for b in fp(smi[i]).GetOnBits()) for i in pick]})
    print(f"rows {len(smi)} bits {bits.shape} seconds {time.time() - t0:.0f}")


def check():
    pool = load_pool()
    n = len(pool["mass"])
    bits = np.load(COCONUT_BITS, mmap_mode="r")
    assert n == 468568 and bits.shape == (n, 256)
    assert np.all(np.diff(pool["mass"]) >= 0)
    idx = pool_of(pool, 300.0)
    c = 300.0 - OFFSET_DA
    assert len(idx) > 0 and np.all(np.abs(pool["mass"][idx] - c) <= PPM * 1e-6 * c + 1e-12)
    pad = pad_nearest(pool, 300.0, 60, set(pool["k14"][idx]))
    assert len(pad) == 60 and not set(pad) & set(idx.tolist())
    fc = load_json(FPCHECK)
    assert len(fc["smiles"]) == 20
    assert all(sorted(int(b) for b in fp(s).GetOnBits()) == ob for s, ob in zip(fc["smiles"], fc["onbits"]))
    assert np.array_equal(bits[12345], bits_packed(pool["smi"][12345]))
    print(f"v_coconut check ok rows {n} pool_at_300 {len(idx)}")


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
