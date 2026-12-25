import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from v_contract import MORGAN_RADIUS, NBITS, TAUT_MAX_HEAVY, TAUT_MAX_TAUTOMERS

RDLogger.DisableLog("rdApp.*")
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=NBITS)
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(TAUT_MAX_TAUTOMERS)


def mol(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def fp(smiles):
    m = mol(smiles)
    return _GEN.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(NBITS)


def bits_packed(smiles):
    b = np.zeros(NBITS, np.uint8)
    m = mol(smiles)
    if m is not None:
        b[list(_GEN.GetFingerprint(m).GetOnBits())] = 1
    return np.packbits(b)


def unpack_bits(packed):
    return np.unpackbits(np.asarray(packed, np.uint8), axis=-1)[..., :NBITS]


def tanimoto_packed(a, B):
    a = np.asarray(a, np.uint8)
    B = np.asarray(B, np.uint8)
    inter = np.unpackbits(B & a, axis=1).sum(1).astype(np.float64)
    union = np.unpackbits(B | a, axis=1).sum(1).astype(np.float64)
    return np.where(union > 0, inter / np.maximum(union, 1.0), 0.0).astype(np.float32)


def k14(smiles):
    m = mol(smiles)
    if m is None:
        return None
    try:
        key = Chem.MolToInchiKey(m)
    except Exception:
        return None
    return key[:14] if key else None


def taut_k14(smiles):
    m = mol(smiles)
    if m is None:
        return None
    if m.GetNumHeavyAtoms() > TAUT_MAX_HEAVY:
        return k14(smiles)
    try:
        key = Chem.MolToInchiKey(_TAUT.Canonicalize(m))
    except Exception:
        return k14(smiles)
    return key[:14] if key else k14(smiles)


def exact_mass(smiles):
    m = mol(smiles)
    return float(Descriptors.ExactMolWt(m)) if m is not None else float("nan")


if __name__ == "__main__":
    a = bits_packed("CCO")
    assert a.shape == (256,) and a.dtype == np.uint8
    assert int(unpack_bits(a).sum()) == len(list(fp("CCO").GetOnBits()))
    assert abs(float(tanimoto_packed(a, a[None])[0]) - 1.0) < 1e-9
    t_rd = DataStructs.TanimotoSimilarity(fp("CCO"), fp("CCN"))
    assert abs(t_rd - float(tanimoto_packed(a, bits_packed("CCN")[None])[0])) < 1e-6
    assert k14("CC(=O)C") != k14("CC(O)=C")
    assert taut_k14("CC(=O)C") == taut_k14("CC(O)=C")
    assert mol("not a smiles") is None and k14("") is None
    assert abs(exact_mass("CCO") - 46.041865) < 1e-4
    print("v_chem selftest ok")
