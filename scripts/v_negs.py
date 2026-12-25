import argparse
import multiprocessing as mp
import os
import zlib

import numpy as np
import pyarrow.parquet as pq
from rdkit import RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from v_contract import EXCLUSION, GRP_E, GRP_N, NETDIR, NNEG_STORE

HALF_WINDOW = 400
LC_BUCKETS = 8
VAL_MOD = 20
POOL_NAMES = ("E", "L", "N")


def scaffold_key(item):
    smiles, ik = item
    try:
        key = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)
    except Exception:
        key = ""
    return key or ik


def load_exclusion(path):
    if path == "none":
        return set(), set()
    z = np.load(path)
    return set(z["excl_k14"].tolist()), set(z["ban_k14"].tolist())


def sorted_pool(rows, mass):
    order = rows[np.argsort(mass[rows], kind="stable")]
    return order, mass[order]


def negatives(anchors, pools, pool_of_anchor, mass, bits):
    negs = np.full((len(mass), NNEG_STORE), -1, dtype=np.int32)
    for i, x in zip(anchors.tolist(), pool_of_anchor.tolist()):
        order, pool_mass = pools[x]
        pos = np.searchsorted(pool_mass, mass[i])
        w = order[max(0, pos - HALF_WINDOW):pos + HALF_WINDOW]
        w = w[(w != i) & ~np.all(bits[w] == bits[i], axis=1)]
        w = w[np.argsort(np.abs(mass[w] - mass[i]), kind="stable")][:NNEG_STORE]
        negs[i, :len(w)] = w
    return negs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=NETDIR)
    ap.add_argument("--exclusion", default=EXCLUSION)
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")

    table = pq.read_table(os.path.join(args.data, "moltable.parquet"), columns=["k14", "smiles", "mass", "grp", "in_coconut"])
    k14 = table["k14"].to_numpy(zero_copy_only=False)
    smiles = table["smiles"].to_numpy(zero_copy_only=False)
    mass = table["mass"].to_numpy(zero_copy_only=False)
    grp = table["grp"].to_numpy(zero_copy_only=False)
    in_coconut = table["in_coconut"].to_numpy(zero_copy_only=False).astype(bool)
    bits = np.load(os.path.join(args.data, "molbits.npy"))
    count = np.load(os.path.join(args.data, "molspec.npz"))["count"]
    n = len(k14)

    excl, _ = load_exclusion(args.exclusion)
    in_excl = np.fromiter((k in excl for k in k14), dtype=bool, count=n)
    anchors = np.flatnonzero((count > 0) & ~in_excl)
    excluded = int(((count > 0) & in_excl).sum())

    pool_masks = (grp == GRP_E, (grp == GRP_N) & ~in_coconut, grp == GRP_N)
    is_anchor = (count > 0) & ~in_excl
    pools = [sorted_pool(np.flatnonzero(m & is_anchor), mass) for m in pool_masks]
    pool_of_anchor = np.where(grp[anchors] == GRP_E, 0, np.where((grp[anchors] == GRP_N) & ~in_coconut[anchors], 1, 2))
    negs = negatives(anchors, pools, pool_of_anchor, mass, bits)

    with mp.get_context("fork").Pool(10) as workers:
        keys = workers.map(scaffold_key, zip(smiles[anchors].tolist(), k14[anchors].tolist()), chunksize=500)
    is_val = np.array([zlib.crc32(k.encode()) % VAL_MOD == 0 for k in keys], dtype=bool)
    lc = np.full(n, -1, dtype=np.int8)
    lc[anchors] = [zlib.crc32((k + "|lc").encode()) % LC_BUCKETS for k in keys]
    train_ids = anchors[~is_val].astype(np.int32)
    val_ids = anchors[is_val].astype(np.int32)

    np.save(os.path.join(args.data, "negs.npy"), negs)
    np.savez(os.path.join(args.data, "split.npz"), train_ids=train_ids, val_ids=val_ids, lc=lc)

    own = negs[anchors]
    first = own[:, :31]
    dmass = np.abs(mass[first] - mass[anchors][:, None])[first >= 0]
    median = float(np.median(dmass)) if len(dmass) else float("nan")
    sizes = " ".join(f"{name}_anchors {int((pool_of_anchor == x).sum())}" for x, name in enumerate(POOL_NAMES))
    print(f"anchors {len(anchors)} excluded {excluded} train {len(train_ids)} val {len(val_ids)} "
          f"val_frac {len(val_ids) / max(len(anchors), 1):.4f} {sizes} "
          f"short_neg_rows {int((own < 0).any(axis=1).sum())} median_dmass_first31 {median:.6f}")


if __name__ == "__main__":
    main()
