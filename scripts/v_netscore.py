import argparse
import os
import pickle
import time

import numpy as np
import torch

import v_contract as C
from v_netinfer import NetScorer
from v_spec import bin_query, dense_numpy


def load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def shuffle_partners(cache):
    partner = np.arange(len(cache))
    for name in sorted({d["set"] for d in cache}):
        idx = np.array([i for i, d in enumerate(cache) if d["set"] == name])
        perm = np.random.default_rng(0).permutation(len(idx))
        partner[idx[perm]] = idx[np.roll(perm, 1)]
    return partner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--run_dir")
    ap.add_argument("--evalq", default=C.EVALQ)
    ap.add_argument("--out")
    args = ap.parse_args()
    run_dir = args.run_dir or os.path.join(C.RUNS, args.run)
    out = args.out or os.path.join(C.EVAL, "netscores_" + args.run + ".pkl")
    start = time.time()
    cache = load_pickle(C.SCREEN_CACHE)["cache"]
    ev = load_pickle(args.evalq)
    assert len(ev) == len(cache)
    assert all((e["set"], e["ik"]) == (d["set"], d["ik"]) for e, d in zip(ev, cache))
    scorer = NetScorer(run_dir)
    torch.set_num_threads(4)
    inputs = np.zeros((len(cache), C.D_IN), np.float32)
    has = np.zeros(len(cache), bool)
    for i, (e, d) in enumerate(zip(ev, cache)):
        binned = bin_query(e["spectra"])
        has[i] = bool(binned)
        if has[i]:
            inputs[i] = dense_numpy(binned, d["M"], ce=bool(scorer.cfg.get("ce", 0)))
    partner = shuffle_partners(cache)
    blank = np.zeros(C.D_IN, np.float32)
    real, shuffled, molonly = [], [], []
    for i, d in enumerate(cache):
        bits = d["bits"]
        real.append(scorer.score_x(inputs[i], bits) if has[i] else np.zeros(len(bits), np.float32))
        shuffled.append(scorer.score_x(inputs[partner[i]], bits))
        molonly.append(scorer.score_x(blank, bits))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".tmp", "wb") as fh:
        pickle.dump({"run": args.run, "keys": [(d["set"], d["ik"]) for d in cache],
                     "real": real, "shuffled": shuffled, "molonly": molonly}, fh, protocol=4)
    os.replace(out + ".tmp", out)
    print(f"netscores {args.run} n {len(cache)} with_spectra {int(has.sum())} seconds {time.time() - start:.1f}")


if __name__ == "__main__":
    main()
