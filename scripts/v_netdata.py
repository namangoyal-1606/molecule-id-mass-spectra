import multiprocessing as mp
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from v_chem import bits_packed, exact_mass
from v_coconut import load_pool
from v_contract import (COCONUT_BITS, GRP_COCONUT_ONLY, GRP_E, GRP_N, MAX_SPEC_PER_MOL, MIN_PEAKS, NET_ADDUCTS, NETDIR,
                        NPEAK, TRAIN_PARQUET, ensure_dirs)
from v_spec import bin_spectrum, ce_mask

TRAIN_GROUPS = range(20)
row_of = {}


def read_group(g, columns):
    return pq.ParquetFile(TRAIN_PARQUET).read_row_group(g, columns=columns, use_threads=False)


def first_smiles_and_enveda():
    first_smi, has_e = {}, set()
    for g in TRAIN_GROUPS:
        t = read_group(g, ["inchikey14", "normalized_smiles", "ingest_lib"])
        iks = t.column("inchikey14").to_pylist()
        for ik, smi, lib in zip(iks, t.column("normalized_smiles").to_pylist(), t.column("ingest_lib").to_pylist()):
            if ik is None:
                continue
            first_smi.setdefault(ik, smi)
            if lib == "enveda-180":
                has_e.add(ik)
    return first_smi, has_e


def mol_features(smiles):
    return bits_packed(smiles), exact_mass(smiles)


def list_column(table, name):
    arr = table.column(name).combine_chunks()
    values = arr.flatten().to_numpy(zero_copy_only=False)
    lengths = arr.value_lengths().fill_null(0).to_numpy(zero_copy_only=False)
    return values, np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])


def bin_group(g):
    t = read_group(g, ["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
                       "collision_energy_ev"])
    code_of = {a: i for i, a in enumerate(NET_ADDUCTS)}
    iks = t.column("inchikey14").to_pylist()
    adducts = t.column("adduct").to_pylist()
    precursors = t.column("precursor_mz").to_numpy(zero_copy_only=False)
    mzs, mz_off = list_column(t, "ms2_mzs")
    ints, int_off = list_column(t, "ms2_normalized_intensities")
    energies = t.column("collision_energy_ev").to_pylist()
    n_rows = t.num_rows
    del t
    mol = np.empty(n_rows, np.int32)
    code = np.empty(n_rows, np.int8)
    fidx = np.empty((n_rows, NPEAK), np.int16)
    lidx = np.empty((n_rows, NPEAK), np.int16)
    val = np.empty((n_rows, NPEAK), np.float16)
    ce = np.empty(n_rows, np.uint8)
    k = 0
    for r in range(n_rows):
        c = code_of.get(adducts[r])
        m = row_of.get(iks[r])
        if c is None or m is None:
            continue
        f, l, v, n = bin_spectrum(mzs[mz_off[r]:mz_off[r + 1]], ints[int_off[r]:int_off[r + 1]], float(precursors[r]))
        if n < MIN_PEAKS:
            continue
        mol[k], code[k], fidx[k], lidx[k], val[k] = m, c, f, l, v
        ce[k] = ce_mask(energies[r] or [])
        k += 1
    return mol[:k].copy(), code[:k].copy(), fidx[:k].copy(), lidx[:k].copy(), val[:k].copy(), ce[:k].copy()


def capped_order(mol, n_mol):
    order = np.argsort(mol, kind="stable")
    count = np.bincount(mol, minlength=n_mol)
    start = np.cumsum(count) - count
    keep = np.ones(len(order), bool)
    rng = np.random.default_rng(0)
    for i in np.nonzero(count > MAX_SPEC_PER_MOL)[0]:
        c = int(count[i])
        block = np.zeros(c, bool)
        block[rng.choice(c, MAX_SPEC_PER_MOL, replace=False)] = True
        keep[start[i]:start[i] + c] = block
    return order[keep]


def main():
    began = time.time()
    ensure_dirs()
    os.makedirs(NETDIR, exist_ok=True)
    first_smi, has_e = first_smiles_and_enveda()
    lib_k14 = sorted(first_smi)
    print(f"pass 1 done: {len(lib_k14)} molecules, {time.time() - began:.0f} s", flush=True)
    with mp.get_context("fork").Pool(10) as workers:
        feats = workers.map(mol_features, [first_smi[ik] for ik in lib_k14], chunksize=2000)
    good = [i for i, (_, m) in enumerate(feats) if not np.isnan(m)]
    print(f"dropped {len(feats) - len(good)} molecules with nan mass", flush=True)
    lib_set = set(lib_k14)
    lib_k14 = [lib_k14[i] for i in good]
    lib_bits = np.stack([feats[i][0] for i in good])
    lib_mass = np.array([feats[i][1] for i in good], np.float64)
    del feats
    pool = load_pool()
    cbits = np.load(COCONUT_BITS)
    coco_set = set(pool["k14"])
    only = np.array([i for i, ik in enumerate(pool["k14"]) if ik not in lib_set], np.int64)
    n_lib = len(lib_k14)
    n_all = n_lib + len(only)
    k14s = lib_k14 + [str(pool["k14"][i]) for i in only]
    smiles = [first_smi[ik] for ik in lib_k14] + [pool["smi"][i] for i in only]
    mass = np.concatenate([lib_mass, np.asarray(pool["mass"], np.float64)[only]])
    grp = np.full(n_all, GRP_COCONUT_ONLY, np.int8)
    grp[:n_lib] = [GRP_E if (ik in has_e and ik not in coco_set) else GRP_N for ik in lib_k14]
    in_coconut = np.array([ik in coco_set for ik in k14s], bool)
    molbits = np.concatenate([lib_bits, cbits[only]])
    row_of.update({ik: i for i, ik in enumerate(lib_k14)})
    del pool, cbits, lib_bits, first_smi, has_e, coco_set, lib_set
    with mp.get_context("fork").Pool(3) as workers:
        parts = workers.map(bin_group, list(TRAIN_GROUPS), chunksize=1)
    arrays = [np.concatenate([p[j] for p in parts]) for j in range(6)]
    del parts
    print(f"pass 2 done: {len(arrays[0])} spectra before cap, {time.time() - began:.0f} s", flush=True)
    sel = capped_order(arrays[0], n_all)
    mol, code, fidx, lidx, val, ce = (a[sel] for a in arrays)
    del arrays
    count = np.bincount(mol, minlength=n_all).astype(np.int32)
    start = (np.cumsum(count, dtype=np.int64) - count).astype(np.int64)
    table = pa.table({"k14": pa.array(k14s, pa.string()), "smiles": pa.array(smiles, pa.string()),
                      "mass": pa.array(mass, pa.float64()), "grp": pa.array(grp, pa.int8()),
                      "in_coconut": pa.array(in_coconut, pa.bool_()), "n_spec": pa.array(count, pa.int32())})
    pq.write_table(table, os.path.join(NETDIR, "moltable.parquet"))
    np.save(os.path.join(NETDIR, "molbits.npy"), molbits)
    np.savez(os.path.join(NETDIR, "spectra.npz"), mol=mol, code=code, fidx=fidx, lidx=lidx, val=val, ce=ce)
    np.savez(os.path.join(NETDIR, "molspec.npz"), start=start, count=count)
    print(f"N {n_all} library {n_lib} coconut_only {len(only)} anchors_with_spectra {int((count > 0).sum())} "
          f"S {len(mol)} E {int((grp == GRP_E).sum())} N_grp {int((grp == GRP_N).sum())} seconds {time.time() - began:.0f} "
          f"ce_unknown {float((ce == 8).mean()):.4f} ce_multiband {float(np.isin(ce, (3, 5, 6, 7)).mean()):.4f}")


if __name__ == "__main__":
    main()
