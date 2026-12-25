import re

import numpy as np

EL = ("C", "H", "N", "O", "P", "S", "Cl", "Br", "F", "I")
MASS = np.array([12.0, 1.00782503, 14.0030740, 15.9949146, 30.9737620, 31.9720707, 34.96885268, 78.9183371, 18.99840322,
                 126.904473])
WIDTH = (8, 9, 6, 7, 4, 4, 4, 4, 6, 4)
SHIFT = tuple(int(sum(WIDTH[:i])) for i in range(len(WIDTH)))
PROTON = 1.007276
MAX_TABLE = 3000000
REL_TOL = 15e-6
ABS_TOL = 0.003


def counts_of_smiles(smi):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None:
        return None
    counts = np.zeros(len(EL), np.int64)
    for element, number in re.findall(r"([A-Z][a-z]?)(\d*)", CalcMolFormula(mol)):
        if element not in EL:
            return None
        counts[EL.index(element)] += int(number) if number else 1
    if any(int(c) >= (1 << w) for c, w in zip(counts, WIDTH)):
        return None
    return counts


def key_of(counts):
    return int(sum(int(c) << s for c, s in zip(counts, SHIFT)))


def subform_table(counts):
    present = [i for i in range(len(EL)) if counts[i] > 0]
    size = 1
    for i in present:
        size *= int(counts[i]) + 1
    if size > MAX_TABLE:
        return np.zeros(0, np.float64), np.zeros(0, np.int64)
    mass = np.zeros(1, np.float64)
    key = np.zeros(1, np.int64)
    for i in present:
        steps = np.arange(int(counts[i]) + 1)
        mass = (mass[:, None] + MASS[i] * steps[None]).ravel()
        key = (key[:, None] + (steps.astype(np.int64) << SHIFT[i])[None]).ravel()
    order = np.argsort(mass, kind="stable")
    return mass[order], key[order]


def annotate(mz, negative, counts, table):
    mz = np.asarray(mz, np.float64)
    fkey = np.full(len(mz), -1, np.int64)
    lkey = np.full(len(mz), -1, np.int64)
    mass, key = table
    if len(mz) == 0 or len(mass) == 0:
        return fkey, lkey
    q = mz + PROTON if negative else mz - PROTON
    tol = np.maximum(REL_TOL * q, ABS_TOL)
    j = np.searchsorted(mass, q)
    left = np.clip(j - 1, 0, len(mass) - 1)
    right = np.clip(j, 0, len(mass) - 1)
    best = np.where(np.abs(q - mass[left]) <= np.abs(q - mass[right]), left, right)
    ok = np.abs(q - mass[best]) <= tol
    fkey[ok] = key[best[ok]]
    loss = key_of(counts) - fkey
    lkey[ok & (loss > 0)] = loss[ok & (loss > 0)]
    return fkey, lkey


def vocab_ids(keys, vocab):
    keys = np.asarray(keys, np.int64)
    if len(vocab) == 0:
        return np.full(len(keys), -1, np.int16)
    idx = np.clip(np.searchsorted(vocab, keys), 0, len(vocab) - 1)
    return np.where((keys >= 0) & (vocab[idx] == keys), idx, -1).astype(np.int16)


def dense_formula(fid, lid, val, negative, VF, VL):
    out = np.zeros(2 * VF + 2 * VL, np.float32)
    fid = np.asarray(fid).astype(np.int64)
    lid = np.asarray(lid).astype(np.int64)
    val = np.asarray(val).astype(np.float32)
    f = fid >= 0
    np.maximum.at(out, fid[f] + (VF if negative else 0), val[f])
    g = lid >= 0
    np.maximum.at(out, 2 * VF + lid[g] + (VL if negative else 0), val[g])
    return out


def dense_formula_many(items, VF, VL):
    out = np.zeros(2 * VF + 2 * VL, np.float32)
    for fid, lid, val, negative in items:
        out = np.maximum(out, dense_formula(fid, lid, val, negative, VF, VL))
    return out


if __name__ == "__main__":
    counts = counts_of_smiles("OC(=O)c1ccccc1O")
    assert counts is not None and key_of(counts) == key_of(np.array([7, 6, 0, 3, 0, 0, 0, 0, 0, 0]))
    table = subform_table(counts)
    fkey, lkey = annotate(np.array([121.0284, 121.0284 + 0.37]), False, counts, table)
    want_f = key_of(np.array([7, 4, 0, 2, 0, 0, 0, 0, 0, 0]))
    want_l = key_of(np.array([0, 2, 0, 1, 0, 0, 0, 0, 0, 0]))
    assert fkey[0] == want_f and lkey[0] == want_l and fkey[1] == -1 and lkey[1] == -1
    assert counts_of_smiles("[Fe]") is None and counts_of_smiles("not a smiles") is None
    vocab = np.array(sorted([want_f, 5]), np.int64)
    ids = vocab_ids(np.array([want_f, -1, 7]), vocab)
    assert ids[0] == int(np.searchsorted(vocab, want_f)) and ids[1] == -1 and ids[2] == -1
    d = dense_formula(np.array([2, -1]), np.array([1, 2]), np.array([0.5, 0.9]), True, 4, 3)
    assert d.shape == (14,) and d[4 + 2] == np.float32(0.5) and d[8 + 3 + 1] == np.float32(0.5) and d[8 + 3 + 2] == np.float32(0.9)
    print("w_formula selftest ok")
