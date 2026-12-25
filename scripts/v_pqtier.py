import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from v_chem import bits_packed, fp
from v_contract import NBITS
from v_rank import nap_scores, softplus

KIND = "casmi-pq-index"
FORMAT = 1
FILES = ("mass.npy", "k14.npy", "npat.npy", "nsid.npy", "off.npy", "blob.npy")
DEFAULTS = {"k": 1000, "ratio": 0.25, "s": 1.665, "delta": -8.143, "kappa": 1.013, "shift": -3.0, "ppm": 10.0, "offset": 0.00065,
            "max_window": 300000, "budget_seconds": 9000.0, "verify": "sha256", "wide": False, "wide_k": 8000, "wide_cut": "mass",
            "wide_parse": 8000, "wide_until": 0.5}


def fp_bits(smiles):
    f = fp(smiles)
    b = np.zeros(NBITS, np.uint8)
    b[list(f.GetOnBits())] = 1
    return f, np.packbits(b)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def find_manifest(root):
    found = []
    for base, dirs, files in os.walk(root, followlinks=True):
        dirs.sort()
        if "manifest.json" not in files:
            continue
        try:
            with open(os.path.join(base, "manifest.json")) as fh:
                data = json.load(fh)
        except Exception:
            continue
        if isinstance(data, dict) and data.get("kind") == KIND:
            found.append((base, data))
    return found


def verify(base, manifest, mode):
    files = manifest.get("files", {})
    if manifest.get("format") != FORMAT or set(files) != set(FILES):
        raise RuntimeError("manifest layout mismatch")
    for name in FILES:
        path = os.path.join(base, name)
        if not os.path.isfile(path) or os.path.getsize(path) != int(files[name]["bytes"]):
            raise RuntimeError(f"size mismatch {name}")
    if mode == "sha256":
        with ThreadPoolExecutor(4) as pool:
            sums = list(pool.map(lambda n: digest(os.path.join(base, n)), FILES))
        for name, got in zip(FILES, sums):
            if got != files[name]["sha256"]:
                raise RuntimeError(f"sha256 mismatch {name}")


class PQTier:
    def __init__(self, base, params, coconut_k14, deadline):
        self.p = dict(DEFAULTS, **params)
        self.deadline = deadline
        self.mass = np.load(os.path.join(base, "mass.npy"), mmap_mode="r")
        self.k14 = np.load(os.path.join(base, "k14.npy"), mmap_mode="r")
        self.npat = np.load(os.path.join(base, "npat.npy"), mmap_mode="r")
        self.nsid = np.load(os.path.join(base, "nsid.npy"), mmap_mode="r")
        self.off = np.load(os.path.join(base, "off.npy"), mmap_mode="r")
        self.blob = np.load(os.path.join(base, "blob.npy"), mmap_mode="r")
        n = len(self.mass)
        if not (len(self.k14) == len(self.npat) == len(self.nsid) == n and len(self.off) == n + 1 and self.k14.dtype == np.dtype("S14")):
            raise RuntimeError("index arrays inconsistent")
        if int(self.off[n]) != len(self.blob) or not np.all(np.diff(self.mass[::9973]) >= 0):
            raise RuntimeError("index content inconsistent")
        self.coconut = np.sort(np.array([str(k).encode() for k in coconut_k14], dtype="S14"))

    def smiles(self, idx):
        return [bytes(self.blob[int(self.off[i]):int(self.off[i + 1])]).decode() for i in idx]

    def merge(self, M, tops, sumw, comb, net, spectra, Mx, scores, pool_mass, psmi, pool_k14):
        if self.p.get("wide") and time.time() < self.deadline - (1.0 - float(self.p["wide_until"])) * float(self.p["budget_seconds"]):
            try:
                out = self._merge(M, tops, sumw, comb, net, spectra, Mx, scores, pool_mass, psmi, pool_k14, True)
                if out is not None:
                    return out
            except Exception:
                pass
        return self._merge(M, tops, sumw, comb, net, spectra, Mx, scores, pool_mass, psmi, pool_k14, False)

    def _wide(self, c, a, b, free, sel, spectra, Mx, net):
        p = self.p
        if p["wide_cut"] == "prior":
            return np.argsort(-sel, kind="stable")[:int(p["wide_k"])], None
        near = np.argsort(np.abs(np.asarray(self.mass[a:b], np.float64)[free] - c), kind="stable")
        if p["wide_cut"] == "mass":
            return near[:int(p["wide_k"])], None
        if p["wide_cut"] != "net":
            raise RuntimeError("unknown wide_cut")
        parse = near[:int(p["wide_parse"])]
        tsmi = self.smiles(a + free[parse])
        pairs = [fp_bits(s) for s in tsmi]
        packed = np.stack([b for _, b in pairs])
        tnet = np.asarray(net.score(spectra, Mx, packed), np.float64)
        keep = np.argsort(-tnet, kind="stable")[:int(p["wide_k"])]
        return parse[keep], ([tsmi[j] for j in keep], [pairs[j][0] for j in keep], tnet[keep])

    def _merge(self, M, tops, sumw, comb, net, spectra, Mx, scores, pool_mass, psmi, pool_k14, wide):
        p = self.p
        if time.time() > self.deadline or M is None:
            return None
        c = M - p["offset"]
        a, b = np.searchsorted(self.mass, [c - p["ppm"] * 1e-6 * c, c + p["ppm"] * 1e-6 * c])
        a, b = int(a), int(b)
        if b <= a or b - a > p["max_window"]:
            return None
        keys = np.asarray(self.k14[a:b])
        pos = np.clip(np.searchsorted(self.coconut, keys), 0, len(self.coconut) - 1)
        free = np.flatnonzero(self.coconut[pos] != keys)
        if not len(free):
            return None
        _, first = np.unique(keys[free], return_index=True)
        free = free[np.sort(first)]
        lp = np.log1p(np.asarray(self.npat[a:b])[free].astype(np.float64))
        ls = np.log1p(np.asarray(self.nsid[a:b])[free].astype(np.float64))
        sel = p["ratio"] * lp + (1.0 - p["ratio"]) * ls
        k = int(p["k"])
        if wide:
            top, pre = self._wide(c, a, b, free, sel, spectra, Mx, net)
            gidx = a + free[top]
            if pre is None:
                tsmi = self.smiles(gidx)
                pairs = [fp_bits(s) for s in tsmi]
                tfps = [f for f, _ in pairs]
                tnet = np.asarray(net.score(spectra, Mx, np.stack([b for _, b in pairs])), np.float64)
            else:
                tsmi, tfps, tnet = pre
            nap, tsumw = nap_scores(tops, tfps)
        else:
            top = np.argsort(-sel, kind="stable")[:k]
            gidx = a + free[top]
            tsmi = self.smiles(gidx)
            tfps = [fp(s) for s in tsmi]
            nap, tsumw = nap_scores(tops, tfps)
            packed = np.stack([bits_packed(s) for s in tsmi])
            tnet = np.asarray(net.score(spectra, Mx, packed), np.float64)
        x = np.asarray(nap, np.float64) / tsumw if tsumw > 1e-9 else np.zeros(len(tsmi))
        w = softplus(comb["a"])
        logit = p["delta"] + p["shift"] + p["s"] * sel[top] + p["kappa"] * (comb["alpha"] * x + w * tnet)
        if not np.all(np.isfinite(logit)):
            return None
        scores = np.asarray(scores, np.float64)
        allscore = np.concatenate([scores, logit])
        frag = None
        rank_score = allscore
        if p.get("frag_term"):
            frag = "error"
            try:
                from v_fragterm import fb_status
                new, why = fb_status(allscore, psmi + tsmi, spectra, seed=int(round(M * 1000)), coef=p["frag_coef"],
                                     deadline=self.deadline - 0.15 * p["budget_seconds"])
                if new is not None:
                    rank_score, frag = new, "ok"
                elif why in ("no_route", "deadline"):
                    frag = "skip"
            except Exception:
                frag = "error"
        allmass = np.concatenate([np.asarray(pool_mass, np.float64), np.asarray(self.mass[gidx], np.float64)])
        order = np.lexsort((np.arange(len(allscore)), np.abs(allmass - M), -rank_score))
        n0 = len(scores)
        tk = np.asarray(self.k14[gidx])
        ranked = []
        for i in order:
            i = int(i)
            if i < n0:
                ranked.append((psmi[i], pool_k14[i]))
            else:
                ranked.append((tsmi[i - n0], tk[i - n0].decode()))
        return ranked, int(sum(1 for i in order[:25] if i >= n0)), len(tsmi), frag


def open_tier(root, params, coconut_k14, deadline, log=print):
    start = time.time()
    found = find_manifest(root)
    if not found:
        log("pq tier: index manifest not found, tier disabled")
        return None
    base, manifest = found[0]
    try:
        verify(base, manifest, params.get("verify", "sha256"))
        tier = PQTier(base, params, coconut_k14, deadline)
    except Exception as e:
        log(f"pq tier: disabled ({e!r})")
        return None
    log(f"pq tier: index verified and opened in {time.time() - start:.1f}s at {base}")
    return tier
