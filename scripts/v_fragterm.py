import time

import numpy as np

import fx_feat as FX
import w_frag as WG


def fb_status(scores, smiles, spectra, seed, coef, n_top=100, n_sample=150, deadline=None):
    try:
        if deadline is not None and time.time() > deadline:
            return None, "deadline"
        scores = np.asarray(scores, np.float64)
        if len(scores) != len(smiles) or len(scores) == 0 or not np.all(np.isfinite(scores)):
            return None, "error"
        routes = WG.query_routes(spectra)
        if not routes or not any(len(v[0]) for v in routes.values()):
            return None, "no_route"
        order = np.argsort(-scores, kind="stable")
        top = order[:n_top]
        rng = np.random.default_rng(seed)
        sample = np.sort(rng.choice(len(smiles), min(n_sample, len(smiles)), replace=False))
        need = sorted(set(top.tolist()) | set(sample.tolist()))
        pos = {g: k for k, g in enumerate(need)}
        modes = sorted(routes)
        empty = {m: (np.zeros(0), np.zeros(0), np.zeros(1)) for m in modes}
        cache = {}
        ion_sets = []
        for g in need:
            smi = smiles[g]
            if smi not in cache:
                pieces = WG.fragments(smi)
                cache[smi] = empty if pieces is None else {m: WG.ions(pieces, m) for m in modes}
            ion_sets.append(cache[smi])
        L, X, qs = FX.peak_matrices(ion_sets, routes, modes)
        s_rows = np.array([pos[g] for g in sample], int)
        t_rows = np.array([pos[g] for g in top], int)
        fb, _ = FX.fb_values(L, X, qs, s_rows, t_rows)
        fb = np.asarray(fb, np.float64)
        if len(fb) != len(top) or not np.all(np.isfinite(fb)):
            return None, "error"
        new_scores = scores.copy()
        new_scores[top] += float(coef) * (fb - fb.min())
        if not np.all(np.isfinite(new_scores)):
            return None, "error"
        return new_scores, "ok"
    except Exception:
        return None, "error"


def fb_rerank(scores, smiles, spectra, seed, coef, n_top=100, n_sample=150, deadline=None):
    return fb_status(scores, smiles, spectra, seed, coef, n_top, n_sample, deadline)[0]
