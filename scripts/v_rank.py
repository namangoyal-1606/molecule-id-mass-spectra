import csv
import math
import os

import numpy as np
from rdkit import DataStructs

from v_chem import fp
from v_chem import k14 as smiles_k14
from v_chem import mol, taut_k14
from v_contract import FILLER, K_NAP, LOOKUP_TOL_DA, N_OUT, NAP_MID, NAP_SLOPE, ROUTES, TMP


def nap_scores(tops, pool_fps):
    P = len(pool_fps)
    W, rows = [], []
    for route in ROUTES:
        for t in tops.get(route, [])[:K_NAP]:
            if t["m1"] <= 0 or P == 0:
                continue
            T = np.array(DataStructs.BulkTanimotoSimilarity(t["fp"], list(pool_fps)), dtype=np.float64)
            rows.append(1.0 / (1.0 + np.exp(-NAP_SLOPE * (T - NAP_MID))))
            W.append(float(t["m1"]))
    if not W:
        return np.zeros(P), 0.0
    return np.asarray(W) @ np.stack(rows), float(sum(W))


def softplus(v):
    return math.log1p(math.exp(-abs(v))) + max(v, 0.0)


def combine(nap, sumw, net, comb, pop=None):
    nap = np.asarray(nap, np.float64)
    if comb is None or net is None or comb.get("variant") not in ("v1", "v2") or len(nap) == 0:
        return nap
    z = comb["alpha"] * nap / sumw if sumw > 1e-9 else np.zeros(len(nap))
    e = np.exp(z - z.max())
    pmax = float(e.max() / e.sum())
    b = comb["b"] if comb["variant"] == "v2" else 0.0
    w = softplus(comb["a"] + b * (pmax - 0.5))
    scores = z + w * np.asarray(net, np.float64)
    c = comb.get("c", 0.0)
    if pop is not None and c != 0.0:
        scores = scores + c * np.asarray(pop, np.float64)
    return scores


def order_pool(scores, pool_mass, M):
    P = len(scores)
    return np.lexsort((np.arange(P), np.abs(np.asarray(pool_mass, np.float64) - M), -np.asarray(scores, np.float64)))


def lookup_pick(tops, M, cfg):
    if M is None:
        return []
    best = {}
    for route in ROUTES:
        for t in tops.get(route, []):
            if abs(t["mass"] - M) <= LOOKUP_TOL_DA and t["m1"] >= cfg["tau"] and t.get("peaks", 1 << 30) >= cfg.get("min_peaks", 0):
                if t["k14"] not in best or t["m1"] > best[t["k14"]]["m1"]:
                    best[t["k14"]] = t
    return sorted(best.values(), key=lambda t: (-t["m1"], t["k14"]))[: int(cfg["nmax"])]


def _clean(smi):
    return isinstance(smi, str) and smi != "" and not any(ch in smi for ch in ";,\n\r\" ")


def assemble(lookups, ranked, pad, n=N_OUT, taut=True):
    out, seen_k, seen_t = [], set(), set()
    for smi, key in list(lookups) + list(ranked) + list(pad) + [(f, None) for f in FILLER]:
        if len(out) == n:
            break
        if not _clean(smi) or mol(smi) is None:
            continue
        k = key if key else smiles_k14(smi)
        if k is None or k in seen_k:
            continue
        if taut:
            t = taut_k14(smi)
            if t is not None and t in seen_t:
                continue
            if t is not None:
                seen_t.add(t)
        seen_k.add(k)
        out.append(smi)
    return out


def write_submission(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        for mid, smis in rows:
            w.writerow([mid, ";".join(smis)])


def validate_submission(path, expected_ids):
    errs = []
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != ["molecule_id", "smiles"]:
        return ["bad header"]
    ids = [r[0] for r in rows[1:] if r]
    if len(ids) != len(set(ids)):
        errs.append("duplicate molecule_id")
    missing, extra = set(expected_ids) - set(ids), set(ids) - set(expected_ids)
    if missing or extra:
        errs.append(f"id mismatch: missing {len(missing)}, extra {len(extra)}")
    for r in rows[1:]:
        if len(r) != 2:
            errs.append(f"row with {len(r)} fields")
            continue
        parts = r[1].split(";")
        if len(parts) != N_OUT:
            errs.append(f"{r[0]}: {len(parts)} smiles")
        bad = sum(1 for s in parts if mol(s) is None)
        if bad:
            errs.append(f"{r[0]}: {bad} unparseable")
        if len(set(parts)) != len(parts):
            errs.append(f"{r[0]}: repeated smiles")
    return errs


def _expect_close(a, b, tol=1e-12):
    assert np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0.0, atol=tol), (a, b)


def _selftest_nap():
    pool_fps = [fp(s) for s in ("CCO", "CCCO", "c1ccccc1")]
    tops = {"pos": [{"fp": fp("CCO"), "m1": 0.8}, {"fp": fp("CCN"), "m1": 0.5}]}
    nap, sumw = nap_scores(tops, pool_fps)
    expected = 0.0
    for t in tops["pos"]:
        sim = np.array(DataStructs.BulkTanimotoSimilarity(t["fp"], pool_fps))
        expected = expected + t["m1"] / (1.0 + np.exp(-9.0 * (sim - 0.6)))
    _expect_close(nap, expected)
    assert abs(sumw - 1.3) < 1e-12
    empty, empty_sum = nap_scores({}, pool_fps)
    assert empty_sum == 0.0 and np.array_equal(empty, np.zeros(3))
    for case in ({}, tops):
        none, none_sum = nap_scores(case, [])
        assert none_sum == 0.0 and none.shape == (0,)


def _selftest_combine():
    nap = np.array([1.0, 0.5, 0.2])
    net = np.array([0.1, 0.4, -0.3])
    sumw = 1.3
    _expect_close(combine(nap, sumw, net, None), nap)
    z = 10.0 * nap / sumw
    v1 = {"variant": "v1", "alpha": 10.0, "a": 0.0, "b": 5.0}
    _expect_close(combine(nap, sumw, net, v1), z + math.log(2.0) * net)
    v2 = dict(v1, variant="v2")
    weights = []
    for values in (nap, np.array([0.5, 0.5, 0.5])):
        base = 10.0 * values / sumw
        w = (combine(values, sumw, net, v2) - base) / net
        e = np.exp(base - base.max())
        _expect_close(w, np.full(3, softplus(5.0 * (e.max() / e.sum() - 0.5))), 1e-9)
        weights.append(w[0])
    assert abs(weights[0] - weights[1]) > 1e-3


def _selftest_order_and_lookup():
    assert order_pool([1, 2, 2], [10.0, 10.003, 10.001], 10.0).tolist() == [2, 1, 0]
    M = 200.0
    near = {"mass": M + 0.005, "m1": 0.9, "k14": "A"}
    far = {"mass": M + 0.02, "m1": 0.95, "k14": "B"}
    second = {"mass": M, "m1": 0.85, "k14": "C"}
    tops = {"pos": [far, near], "neg": [second]}
    assert lookup_pick(tops, M, {"tau": 0.8, "nmax": 5}) == [near, second]
    assert lookup_pick(tops, M, {"tau": 0.8, "nmax": 1}) == [near]
    assert lookup_pick(tops, None, {"tau": 0.8, "nmax": 1}) == []


def _selftest_assemble():
    lookups = [("CC(=O)C", None)]
    ranked = [("CC(O)=C", None), ("CCO", None)]
    assert assemble(lookups, ranked, [], n=3) == ["CC(=O)C", "CCO", "C"]
    assert assemble(lookups, ranked, [], n=3, taut=False) == ["CC(=O)C", "CC(O)=C", "CCO"]


def _selftest_submission():
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f"v_rank_selftest_{os.getpid()}.csv")
    good = assemble([], [], [])
    assert len(good) == N_OUT
    ids = ["m1", "m2"]

    def errors(rows, expected=ids):
        write_submission(rows, path)
        return validate_submission(path, expected)

    assert errors([("m1", good), ("m2", good)]) == []
    assert errors([("m1", good), ("m2", good[:24])])
    assert errors([("m1", good)])
    assert errors([("m1", good), ("m2", good[:24] + ["C1CC"])])
    with open(path, "w") as fh:
        fh.write("id,smiles\n")
    assert validate_submission(path, ids)
    os.remove(path)


if __name__ == "__main__":
    _selftest_nap()
    _selftest_combine()
    _selftest_order_and_lookup()
    _selftest_assemble()
    _selftest_submission()
    print("v_rank selftest ok")
