import pickle

import numpy as np
import pyarrow.parquet as pq

import v_contract as C

COLUMNS = ["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
ENVEDA_GROUP = 20
LAST_GROUP = 20


def raw_spectrum(adduct, precursor_mz, mzs, ints, ce):
    return dict(
        adduct=str(adduct),
        precursor_mz=float(precursor_mz),
        mzs=np.asarray(mzs, np.float64),
        ints=np.asarray(ints, np.float64),
        ce=list(ce) if ce is not None else [],
    )


def collect_spectra(cache):
    want_A = {d["ik"] for d in cache if d["set"] == "A"}
    want_B = {d["ik"] for d in cache if d["set"] == "B"}
    spec_A, spec_B = {}, {}
    pf = pq.ParquetFile(C.TRAIN_PARQUET)
    for gi in range(LAST_GROUP + 1):
        df = pf.read_row_group(gi, columns=COLUMNS).to_pandas()
        rows = zip(
            df["inchikey14"], df["adduct"], df["precursor_mz"],
            df["ms2_mzs"], df["ms2_normalized_intensities"], df["collision_energy_ev"],
        )
        for ik, adduct, precursor_mz, mzs, ints, ce in rows:
            if gi == ENVEDA_GROUP and ik in want_A:
                spec_A.setdefault(ik, []).append(raw_spectrum(adduct, precursor_mz, mzs, ints, ce))
            elif gi < ENVEDA_GROUP and ik in want_B:
                spec_B.setdefault(ik, []).append(raw_spectrum(adduct, precursor_mz, mzs, ints, ce))
        del df
    return spec_A, spec_B


def main():
    C.ensure_dirs()
    with open(C.SCREEN_CACHE, "rb") as fh:
        cache = pickle.load(fh)["cache"]
    spec_A, spec_B = collect_spectra(cache)
    out = []
    for d in cache:
        source = spec_A if d["set"] == "A" else spec_B
        out.append(dict(set=d["set"], ik=d["ik"], M=d["M"], spectra=source.get(d["ik"], [])))
    with open(C.EVALQ, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    n_A = sum(len(r["spectra"]) for r in out if r["set"] == "A")
    n_B = sum(len(r["spectra"]) for r in out if r["set"] == "B")
    empty = sum(1 for r in out if not r["spectra"])
    print(f"evalq {len(out)} A_spectra {n_A} B_spectra {n_B} empty {empty}")


if __name__ == "__main__":
    main()
