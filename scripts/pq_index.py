import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.expanduser("~/projects/ml_study")
POOL = os.path.join(ROOT, "data", "pubchem", "pubchem_pool.parquet")
PQ = os.path.join(ROOT, "data", "work", "pq")
INDEX = os.path.join(PQ, "index")
PPM = 10.0
OFFSET_DA = 0.00065


def string_parts(column):
    arr = column.combine_chunks()
    offsets = np.frombuffer(arr.buffers()[1], dtype=np.int64)[arr.offset:arr.offset + len(arr) + 1]
    data = np.frombuffer(arr.buffers()[2], dtype=np.uint8)
    return offsets, data


def build():
    os.makedirs(INDEX, exist_ok=True)
    t0 = time.time()
    pf = pq.ParquetFile(POOL)
    mass = pq.read_table(POOL, columns=["mass"]).column("mass").to_numpy().astype(np.float64)
    n = len(mass)
    perm = np.argsort(mass, kind="stable")
    inv = np.empty(n, np.int64)
    inv[perm] = np.arange(n)
    np.save(os.path.join(INDEX, "mass.npy"), mass[perm])
    del perm, mass
    k14 = np.empty(n, "S14")
    npat = np.empty(n, np.uint32)
    nsid = np.empty(n, np.uint32)
    lens = np.empty(n, np.uint32)
    start = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["smiles", "inchikey14", "n_patent", "n_sid"])
        m = t.num_rows
        pos = inv[start:start + m]
        k14[pos] = np.array(t.column("inchikey14").to_pylist(), dtype="S14")
        npat[pos] = t.column("n_patent").to_numpy()
        nsid[pos] = t.column("n_sid").to_numpy()
        offs, _ = string_parts(t.column("smiles"))
        lens[pos] = np.diff(offs)
        start += m
    np.save(os.path.join(INDEX, "k14.npy"), k14)
    np.save(os.path.join(INDEX, "npat.npy"), npat)
    np.save(os.path.join(INDEX, "nsid.npy"), nsid)
    del k14, npat, nsid
    off = np.zeros(n + 1, np.uint64)
    np.cumsum(lens, dtype=np.uint64, out=off[1:])
    np.save(os.path.join(INDEX, "off.npy"), off)
    blob = np.lib.format.open_memmap(os.path.join(INDEX, "blob.npy"), mode="w+", dtype=np.uint8, shape=(int(off[-1]),))
    start = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["smiles"])
        m = t.num_rows
        offs, data = string_parts(t.column("smiles"))
        ln = np.diff(offs)
        dest = off[inv[start:start + m]].astype(np.int64)
        shift = np.repeat(dest - offs[:-1], ln)
        total = int(ln.sum())
        blob[np.arange(total, dtype=np.int64) + shift] = data[int(offs[0]):int(offs[0]) + total]
        start += m
    blob.flush()
    print(f"rows {n} blob_bytes {int(off[-1])} seconds {time.time() - t0:.0f}")


class PubChemIndex:
    def __init__(self, path=INDEX):
        self.mass = np.load(os.path.join(path, "mass.npy"), mmap_mode="r")
        self.npat = np.load(os.path.join(path, "npat.npy"), mmap_mode="r")
        self.nsid = np.load(os.path.join(path, "nsid.npy"), mmap_mode="r")
        self.k14 = np.load(os.path.join(path, "k14.npy"), mmap_mode="r")
        self.off = np.load(os.path.join(path, "off.npy"), mmap_mode="r")
        self.blob = np.load(os.path.join(path, "blob.npy"), mmap_mode="r")

    def window(self, M, ppm=PPM, offset=OFFSET_DA):
        c = M - offset
        a, b = np.searchsorted(self.mass, [c - ppm * 1e-6 * c, c + ppm * 1e-6 * c])
        return int(a), int(b)

    def smiles(self, idx):
        return [bytes(self.blob[int(self.off[i]):int(self.off[i + 1])]).decode() for i in idx]


def check():
    from rdkit import Chem

    ix = PubChemIndex()
    n = len(ix.mass)
    assert np.all(np.diff(ix.mass[::997]) >= 0)
    rng = np.random.default_rng(0)
    for i in rng.integers(0, n, 20):
        smi = ix.smiles([i])[0]
        m = Chem.MolFromSmiles(smi)
        assert m is not None
        key = Chem.MolToInchiKey(m)[:14]
        assert key == ix.k14[i].decode(), (i, smi, key, ix.k14[i])
    a, b = ix.window(350.0)
    print(f"index check ok rows {n} window_350 {b - a}")


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
