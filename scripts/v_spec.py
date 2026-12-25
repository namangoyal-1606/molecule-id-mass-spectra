import re

import numpy as np

from v_contract import (BIN_PER_DA, CE_EDGES, D_IN, D_X, DUMP, FRAG_BINS, LOSS_BINS, MERGE_GAP, MIN_INT, MIN_PEAKS, MODS, N_CE,
                        NEG_CODES, NET_ADDUCTS, NPEAK, OFF_CE, OFF_EXTRA, OFF_NEG_FRAG, OFF_NEG_LOSS, OFF_POS_FRAG, OFF_POS_LOSS, PREC_CUT, TOL,
                        WINDOW, WINDOW_OFF_TOL)

_EL = {"C": 12.0, "H": 1.00782503, "N": 14.0030740, "O": 15.9949146, "S": 31.9720707, "P": 30.9737620}


def elmass(formula):
    return sum(_EL[e] * (int(n) if n else 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))


OFFS = np.array([0.0] + [sg * elmass(m) for m in MODS for sg in (1, -1)])


def prep(mz, it, pm):
    mz = np.asarray([] if mz is None else mz, float)
    it = np.asarray([] if it is None else it, float)
    k = (it >= MIN_INT) & (mz < pm - PREC_CUT)
    o = np.argsort(mz[k])
    return mz[k][o], np.sqrt(it[k][o])


def merge(specs, gap=MERGE_GAP):
    mz = np.concatenate([s[0] for s in specs])
    it = np.concatenate([s[1] for s in specs])
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    out_m, out_i, k = [], [], 0
    while k < len(mz):
        j = k
        while j + 1 < len(mz) and mz[j + 1] - mz[j] <= gap:
            j += 1
        w = it[k:j + 1]
        out_m.append(float(np.average(mz[k:j + 1], weights=w)))
        out_i.append(float(w.max()))
        k = j + 1
    return np.array(out_m), np.array(out_i)


def match_pairs(ma, mb, shift):
    t = mb + shift
    j = np.searchsorted(t, ma)
    jl, jr = np.clip(j - 1, 0, len(t) - 1), np.clip(j, 0, len(t) - 1)
    jj = np.where(np.abs(ma - t[jl]) < np.abs(ma - t[jr]), jl, jr)
    ok = np.abs(ma - t[jj]) <= TOL
    return np.nonzero(ok)[0], jj[ok]


def greedy_sum(ii, jj, sa, sb):
    if len(ii) == 0:
        return 0.0
    prod = sa[ii] * sb[jj]
    ui, uj, tot = set(), set(), 0.0
    for k in np.argsort(-prod):
        if ii[k] in ui or jj[k] in uj:
            continue
        ui.add(ii[k])
        uj.add(jj[k])
        tot += prod[k]
    return tot


def matched_count(ii, jj, sa, sb):
    if len(ii) == 0:
        return 0
    prod = sa[ii] * sb[jj]
    ui, uj = set(), set()
    for k in np.argsort(-prod):
        if ii[k] in ui or jj[k] in uj:
            continue
        ui.add(ii[k])
        uj.add(jj[k])
    return len(ui)


def m1_peaks(q, p, a, pa):
    (qm, qs), (am, as_) = q, a
    if len(am) == 0 or len(qm) == 0:
        return 0
    i0, j0 = match_pairs(qm, am, 0.0)
    i1, j1 = match_pairs(qm, am, p - pa)
    return matched_count(np.concatenate([i0, i1]), np.concatenate([j0, j1]), qs, as_)


def m1(q, p, a, pa):
    (qm, qs), (am, as_) = q, a
    if len(am) == 0 or len(qm) == 0:
        return 0.0
    i0, j0 = match_pairs(qm, am, 0.0)
    i1, j1 = match_pairs(qm, am, p - pa)
    return greedy_sum(np.concatenate([i0, i1]), np.concatenate([j0, j1]), qs, as_) / ((np.linalg.norm(qs) * np.linalg.norm(as_)) or 1.0)


def window_idx(axis, p):
    a, b = np.searchsorted(axis, [p - WINDOW, p + WINDOW])
    c = set(range(int(a), int(b)))
    for off in OFFS:
        a, b = np.searchsorted(axis, [p + off - WINDOW_OFF_TOL, p + off + WINDOW_OFF_TOL])
        c.update(range(int(a), int(b)))
    return sorted(c)


def bin_spectrum(mz, it, precursor_mz):
    mz = np.asarray([] if mz is None else mz, float)
    it = np.asarray([] if it is None else it, float)
    k = (it >= MIN_INT) & (mz < precursor_mz - PREC_CUT) & (mz >= 0)
    mz, s = mz[k], np.sqrt(it[k])
    if len(mz) > NPEAK:
        o = np.argsort(-s, kind="stable")[:NPEAK]
        mz, s = mz[o], s[o]
    n = len(mz)
    f = np.floor(mz * BIN_PER_DA).astype(np.int64)
    loss = np.floor((precursor_mz - mz) * BIN_PER_DA).astype(np.int64)
    fidx = np.full(NPEAK, -1, np.int16)
    lidx = np.full(NPEAK, -1, np.int16)
    val = np.zeros(NPEAK, np.float16)
    fidx[:n] = np.where((f >= 0) & (f < FRAG_BINS), f, -1)
    lidx[:n] = np.where((loss >= 0) & (loss < LOSS_BINS), loss, -1)
    val[:n] = s
    return fidx, lidx, val, n


def ce_mask(ce):
    if not ce:
        return 8
    m = 0
    for e in ce:
        m |= 1 if e < CE_EDGES[0] else (2 if e < CE_EDGES[1] else 4)
    return m


def bin_query(spectra):
    out = []
    for s in spectra:
        ad = s["adduct"]
        if ad not in NET_ADDUCTS:
            continue
        fidx, lidx, val, n = bin_spectrum(s["mzs"], s["ints"], float(s["precursor_mz"]))
        if n >= MIN_PEAKS:
            out.append((NET_ADDUCTS.index(ad), fidx, lidx, val, ce_mask(s.get("ce") or [])))
    return out


def dense_numpy(binned, mass, ce=True):
    x = np.zeros(D_X, np.float32)
    for code, fidx, lidx, val, cemask in binned:
        neg = code in NEG_CODES
        fo = OFF_NEG_FRAG if neg else OFF_POS_FRAG
        lo = OFF_NEG_LOSS if neg else OFF_POS_LOSS
        v = val.astype(np.float32)
        fc = np.where(fidx >= 0, fidx.astype(np.int64) + fo, DUMP)
        lc = np.where(lidx >= 0, lidx.astype(np.int64) + lo, DUMP)
        np.maximum.at(x, fc, v)
        np.maximum.at(x, lc, v)
        x[OFF_EXTRA + 1 + code] = 1.0
        if ce:
            for b in range(N_CE):
                if cemask & (1 << b):
                    x[OFF_CE + b] = 1.0
    x[OFF_EXTRA] = np.float32(mass / 1000.0)
    return x[:D_IN].copy()


if __name__ == "__main__":
    mz = np.array([50.0, 50.005, 80.0, 120.0, 199.0])
    it = np.array([1.0, 0.5, 0.25, 0.005, 1.0])
    a, b = prep(mz, it, 200.0)
    assert np.allclose(a, [50.0, 50.005, 80.0]) and np.allclose(b, [1.0, np.sqrt(0.5), 0.5])
    m, s = merge([(a, b)])
    assert len(m) == 2 and abs(s[0] - 1.0) < 1e-12
    assert abs(m1((m, s), 200.0, (m, s), 200.0) - 1.0) < 1e-9
    assert len(OFFS) == 51 and OFFS[0] == 0.0
    f, l, v, n = bin_spectrum(mz, it, 200.0)
    assert n == 3 and f[0] == 500 and l[0] == 1500 and f[3] == -1 and v.dtype == np.float16
    x = dense_numpy([(0, f, l, v, 1), (5, f, l, v, 4)], 300.0)
    assert x.shape == (D_IN,) and x[500] == 1.0 and x[OFF_NEG_FRAG + 500] == 1.0 and x[OFF_POS_LOSS + 1500] == 1.0
    assert x[OFF_EXTRA] == np.float32(0.3) and x[OFF_EXTRA + 1] == 1.0 and x[OFF_EXTRA + 6] == 1.0
    assert ce_mask([]) == 8 and ce_mask([20, 40, 60]) == 7 and ce_mask([35.0]) == 2 and ce_mask([50.0]) == 4 and ce_mask([0.0]) == 1
    assert x[OFF_CE:OFF_CE + N_CE].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert dense_numpy([(0, f, l, v, 10)], 300.0)[OFF_CE:OFF_CE + N_CE].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert not dense_numpy([(0, f, l, v, 15)], 300.0, ce=False)[OFF_CE:OFF_CE + N_CE].any()
    spec = {"adduct": "[M+H]+", "precursor_mz": 200.0, "mzs": mz, "ints": it, "ce": []}
    other = {"adduct": "[M]+", "precursor_mz": 200.0, "mzs": mz, "ints": it, "ce": []}
    q = bin_query([spec, other])
    assert len(q) == 1 and q[0][0] == 0 and len(q[0]) == 5 and q[0][4] == 8
    assert window_idx(np.array([100.0, 150.0, 170.0, 250.0]), 160.0) == [1, 2]
    print("v_spec selftest ok")
