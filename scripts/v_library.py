import gc
import os
import pickle
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from v_chem import fp
from v_contract import BUILD, MIN_PEAKS, NA_ADDUCT, NA_SHIFT, NEG_SHIFT, POS_SHIFT, PROTON, ROUTES, T47_LIB, TRAIN_PARQUET
from v_spec import merge, prep

COLS = ["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles", "ingest_lib"]


def group20_pos_k14(train_path):
    t = pq.ParquetFile(train_path).read_row_group(20, columns=["inchikey14", "adduct"]).to_pandas()
    return set(t.loc[t["adduct"] == "[M+H]+", "inchikey14"])


def make_route(axis, mass, k14s, smis, srcs, specs):
    return {"axis": axis, "mass": mass, "k14": k14s, "smi": smis, "src": srcs, "spec": specs}


def pos_route(pos_sp, pos_smi, pos_src):
    entries = []
    for ik in sorted(pos_sp):
        protonated = [x for x in pos_sp[ik] if x[0] == "[M+H]+"]
        if not protonated:
            continue
        entries.append((float(np.median([x[1] for x in protonated])), pos_src[ik], merge([(x[2], x[3]) for x in pos_sp[ik]]),
                        pos_smi[ik], ik))
    entries.sort(key=lambda x: x[0])
    axis = np.array([e[0] for e in entries], np.float64)
    return make_route(axis, axis - PROTON, [e[4] for e in entries], [e[3] for e in entries], [e[1] for e in entries],
                      [e[2] for e in entries])


def neutral_route(spectra, masses, smis, src):
    keys = sorted(spectra, key=lambda k: float(np.median(masses[k])))
    axis = np.array([float(np.median(masses[k])) for k in keys], np.float64)
    return make_route(axis, axis.copy(), keys, [smis[k] for k in keys], [src] * len(keys), [merge(spectra[k]) for k in keys])


def build_library(train_path, groups, exclude_pos_k14=frozenset(), log=print):
    pf = pq.ParquetFile(train_path)
    pos_sp, pos_smi, pos_src = {}, {}, {}
    neg, neg_mass, neg_smi = {}, {}, {}
    na, na_mass, na_smi = {}, {}, {}
    for gi in groups:
        t = pf.read_row_group(gi, columns=COLS).to_pandas()
        for ik, ad, p, mz, it, smi, lib in zip(*(t[c] for c in COLS)):
            if ad in POS_SHIFT:
                if ik in exclude_pos_k14:
                    continue
                pseudo = p - POS_SHIFT[ad]
                m_, s_ = prep(mz, it, pseudo)
                if len(m_) >= MIN_PEAKS:
                    pos_sp.setdefault(ik, []).append((ad, float(pseudo), m_, s_))
                    pos_smi.setdefault(ik, smi)
                    pos_src.setdefault(ik, lib)
            elif ad == NA_ADDUCT:
                a, b = prep(mz, it, p)
                if len(a) >= MIN_PEAKS:
                    na.setdefault(ik, []).append((a, b))
                    na_mass.setdefault(ik, []).append(p - NA_SHIFT)
                    na_smi.setdefault(ik, smi)
            elif ad in NEG_SHIFT:
                pm = p - NEG_SHIFT[ad]
                a, b = prep(mz, it, pm)
                if len(a) >= MIN_PEAKS:
                    neg.setdefault(ik, []).append((a, b))
                    neg_mass.setdefault(ik, []).append(pm + PROTON)
                    neg_smi.setdefault(ik, smi)
        log(f"group {gi}: pos {len(pos_sp)} neg {len(neg)} na {len(na)}")
        del t
    lib = {"meta": {"groups": list(groups), "n_excluded_pos": len(exclude_pos_k14)}}
    lib["pos"] = pos_route(pos_sp, pos_smi, pos_src)
    del pos_sp
    gc.collect()
    lib["neg"] = neutral_route(neg, neg_mass, neg_smi, "neg")
    del neg
    gc.collect()
    lib["na"] = neutral_route(na, na_mass, na_smi, "na")
    del na
    gc.collect()
    return lib


def attach_fps(lib):
    cache = {}
    for r in ROUTES:
        fps = []
        for s in lib[r]["smi"]:
            if s not in cache:
                cache[s] = fp(s)
            fps.append(cache[s])
        lib[r]["fp"] = fps


def library_path(tag):
    return os.path.join(BUILD, f"library_{tag}.pkl")


def load_or_build(tag, groups, exclude_pos_k14=frozenset()):
    path = library_path(tag)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            lib = pickle.load(fh)
    else:
        start = time.time()
        lib = build_library(TRAIN_PARQUET, groups, exclude_pos_k14)
        for r in ROUTES:
            lib[r].pop("fp", None)
        os.makedirs(BUILD, exist_ok=True)
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(lib, fh, protocol=4)
        os.replace(path + ".tmp", path)
        print(f"built and saved library {tag} in {time.time() - start:.0f} s", flush=True)
    attach_fps(lib)
    return lib


def check_t47():
    with open(library_path("t47"), "rb") as fh:
        new = pickle.load(fh)
    with open(T47_LIB, "rb") as fh:
        old = pickle.load(fh)["lib"]
    pos = new["pos"]
    n = len(pos["k14"])
    assert n == len(old), (n, len(old))
    assert np.allclose(pos["axis"], [x[0] for x in old], rtol=0, atol=0)
    assert pos["k14"] == [x[4] for x in old]
    assert pos["smi"] == [x[3] for x in old]
    for i in np.random.default_rng(0).choice(n, 200, replace=False):
        assert np.array_equal(pos["spec"][i][0], old[i][2][0]), i
        assert np.array_equal(pos["spec"][i][1], old[i][2][1]), i
    print(f"check-t47 ok pos {n} neg {len(new['neg']['k14'])} na {len(new['na']['k14'])}")


def main(argv):
    if argv == ["check-t47"]:
        check_t47()
        return 0
    if len(argv) == 2 and argv[0] == "build" and argv[1] in ("t47", "cal"):
        tag = argv[1]
        start = time.time()
        exclude = group20_pos_k14(TRAIN_PARQUET) if tag == "t47" else frozenset()
        lib = load_or_build(tag, range(20), exclude)
        print(f"library {tag} pos {len(lib['pos']['k14'])} neg {len(lib['neg']['k14'])} na {len(lib['na']['k14'])} "
              f"seconds {time.time() - start:.0f}")
        return 0
    print("usage: v_library.py build t47|cal | check-t47")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
