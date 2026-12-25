import json
import os

import numpy as np
import torch

import v_net
import v_spec
from v_contract import FIXTURES, NBITS, PROTON

torch.set_num_threads(1)


class NetScorer:
    def __init__(self, run_dir):
        self.model, self.cfg = v_net.load_run(run_dir, "cpu")
        self.mode = self.cfg["score"]

    def score_x(self, x, pool_bits):
        if len(pool_bits) == 0:
            return np.zeros(0, np.float32)
        cb = torch.from_numpy(np.unpackbits(pool_bits, axis=1)[:, :NBITS].astype(np.float32))[None]
        with torch.no_grad():
            return v_net.scores(self.model, torch.from_numpy(x)[None], cb, self.mode)[0].numpy().astype(np.float32)

    def score(self, spectra, M, pool_bits):
        b = v_spec.bin_query(spectra)
        if not b:
            return np.zeros(len(pool_bits), np.float32)
        return self.score_x(v_spec.dense_numpy(b, M, ce=bool(self.cfg.get("ce", 0))), pool_bits)


class EnsembleScorer:
    def __init__(self, run_dir, members):
        self.scorers = [NetScorer(os.path.join(run_dir, m)) for m in members]
        self.cfg = self.scorers[0].cfg

    def score(self, spectra, M, pool_bits):
        return np.mean([s.score(spectra, M, pool_bits) for s in self.scorers], 0).astype(np.float32)


def member_names(run_dir):
    path = os.path.join(run_dir, "members.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)["members"]


def weights_present(run_dir):
    members = member_names(run_dir)
    if members is None:
        return os.path.exists(os.path.join(run_dir, "weights.npz"))
    return all(os.path.exists(os.path.join(run_dir, m, "weights.npz")) for m in members)


def load_scorer(run_dir):
    members = member_names(run_dir)
    return NetScorer(run_dir) if members is None else EnsembleScorer(run_dir, members)


def selftest():
    import pyarrow.parquet as pq

    import v_chem

    rows = pq.read_table(os.path.join(FIXTURES, "pipe", "test_fix.parquet")).to_pylist()
    spectra = [
        {
            "adduct": r["adduct"],
            "precursor_mz": float(r["precursor_mz"]),
            "mzs": np.asarray(r["ms2_mzs"], np.float64),
            "ints": np.asarray(r["ms2_normalized_intensities"], np.float64),
            "ce": list(r["collision_energy_ev"] or []),
        }
        for r in rows
        if r["molecule_id"] == "m_fix00"
    ]
    assert spectra
    protonated = next(s for s in spectra if s["adduct"] == "[M+H]+")
    M = protonated["precursor_mz"] - PROTON
    pool = pq.read_table(os.path.join(FIXTURES, "pipe", "pool_fix.parquet")).column("smiles").to_pylist()
    bits = np.stack([v_chem.bits_packed(s) for s in pool[:5]])
    scorer = NetScorer(os.path.join(FIXTURES, "runs", "fix"))
    out = scorer.score(spectra, M, bits)
    assert out.shape == (5,) and out.dtype == np.float32 and np.isfinite(out).all()
    direct = scorer.score_x(v_spec.dense_numpy(v_spec.bin_query(spectra), M, ce=bool(scorer.cfg.get("ce", 0))), bits)
    assert np.array_equal(out, direct)
    unsupported = [dict(s, adduct="[M]+") for s in spectra]
    zeros = scorer.score(unsupported, M, bits)
    assert zeros.shape == (5,) and zeros.dtype == np.float32 and not zeros.any()
    empty = scorer.score(spectra, M, bits[:0])
    assert empty.shape == (0,) and empty.dtype == np.float32
    assert scorer.score_x(v_spec.dense_numpy(v_spec.bin_query(spectra), M), bits[:0]).shape == (0,)
    print("v_netinfer selftest ok")


if __name__ == "__main__":
    selftest()
