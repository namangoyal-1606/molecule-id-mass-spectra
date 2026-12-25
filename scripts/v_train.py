import argparse
import math
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import v_net
from v_contract import (D_IN, D_X, DUMP, MAX_SPEC_PER_MOL, N_CE, NEG_CODES, NET_CFG_DEFAULT, NETDIR, OFF_CE, OFF_EXTRA,
                        OFF_NEG_FRAG, OFF_NEG_LOSS, OFF_POS_FRAG, OFF_POS_LOSS, RUNS, TRAIN_DRAW, save_json)
from v_spec import dense_numpy

TUNABLE = ("minutes", "nce", "bce", "nneg", "batch", "e_share", "frac", "seed", "lr", "wd", "dropout", "ce")
VAL_CHUNK = 250
SELFTEST_ANCHORS = 20
TOP_CUT = 25
LOG_FIELDS = ("step", "seconds", "loss", "l_nce", "l_bce", "val_mrr_all", "val_mrr_N", "val_mrr_E", "val_top1_N")


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=NETDIR)
    parser.add_argument("--run", required=True)
    for key in TUNABLE:
        parser.add_argument("--" + key, type=type(NET_CFG_DEFAULT[key]), default=NET_CFG_DEFAULT[key])
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--val_every", type=int, default=1000)
    parser.add_argument("--val_n", type=int, default=4000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.minutes = min(args.minutes, 2.0)
        args.val_every = 100
        args.val_n = 500
    return args


def load_data(folder, dev):
    table = pq.read_table(os.path.join(folder, "moltable.parquet"), columns=["grp", "mass"])
    grp = np.array(table["grp"].to_numpy())
    mass = np.array(table["mass"].to_numpy(), np.float64)
    data = {"grp": grp, "mass_np": mass, "mass": torch.from_numpy(mass.astype(np.float32)).to(dev)}
    data["molbits"] = torch.from_numpy(np.load(os.path.join(folder, "molbits.npy"))).to(dev)
    with np.load(os.path.join(folder, "spectra.npz")) as z:
        for key in ("fidx", "lidx", "val", "ce"):
            data[key] = torch.from_numpy(z[key]).to(dev)
        data["code"] = torch.from_numpy(z["code"].astype(np.int64)).to(dev)
    with np.load(os.path.join(folder, "molspec.npz")) as z:
        for key in ("start", "count"):
            data[key] = torch.from_numpy(z[key].astype(np.int64)).to(dev)
    data["negs"] = torch.from_numpy(np.load(os.path.join(folder, "negs.npy")).astype(np.int32)).to(dev)
    with np.load(os.path.join(folder, "split.npz")) as z:
        for key in ("train_ids", "val_ids", "lc"):
            data[key] = np.array(z[key])
    return data


def unpack(data, rows):
    dev = data["molbits"].device
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    return ((data["molbits"][rows].unsqueeze(-1) >> shifts) & 1).flatten(-2).float()


def build_x(data, a, train, use_ce):
    dev = a.device
    size = a.shape[0]
    start = data["start"][a]
    count = data["count"][a]
    if train:
        width = TRAIN_DRAW
        draw = (torch.rand(size, width, device=dev) * count[:, None]).long()
        r = start[:, None] + torch.minimum(draw, count[:, None] - 1)
        k = 1 + (torch.rand(size, device=dev) * count.clamp(max=width)).long()
        keep = torch.arange(width, device=dev)[None] < k[:, None]
    else:
        width = MAX_SPEC_PER_MOL
        offsets = torch.arange(width, device=dev)[None]
        keep = offsets < count[:, None]
        r = torch.where(keep, start[:, None] + offsets, start[:, None])
    fi = data["fidx"][r].long()
    li = data["lidx"][r].long()
    v = data["val"][r].float() * keep[..., None]
    cd = data["code"][r]
    cm = data["ce"][r].long()
    cb = ((cm[..., None] >> torch.arange(N_CE, device=dev)) & 1).float() * keep[..., None].float()
    neg = (cd >= min(NEG_CODES))[..., None]
    fcol = torch.where(fi >= 0, fi + torch.where(neg, OFF_NEG_FRAG, OFF_POS_FRAG), DUMP)
    lcol = torch.where(li >= 0, li + torch.where(neg, OFF_NEG_LOSS, OFF_POS_LOSS), DUMP)
    if train:
        v = v * (torch.rand_like(v) > 0.1) * (1 + 0.1 * torch.randn_like(v)).clamp(0.5, 1.5)
    x = torch.zeros(size, D_X, device=dev)
    flat = v.view(size, -1)
    x.scatter_reduce_(1, fcol.view(size, -1), flat, "amax", include_self=True)
    x.scatter_reduce_(1, lcol.view(size, -1), flat, "amax", include_self=True)
    x.scatter_reduce_(1, (OFF_EXTRA + 1 + cd).view(size, -1), keep.float().view(size, -1), "amax", include_self=True)
    if use_ce:
        slots = (OFF_CE + torch.arange(N_CE, device=dev)).expand(size, width, N_CE).reshape(size, -1)
        x.scatter_reduce_(1, slots, cb.view(size, -1), "amax", include_self=True)
    x[:, OFF_EXTRA] = data["mass"][a] / 1000
    return x[:, :D_IN]


def check_unpack(data):
    got = unpack(data, torch.zeros(1, dtype=torch.long, device=data["molbits"].device))[0].cpu().numpy()
    want = np.unpackbits(data["molbits"][0].cpu().numpy()).astype(np.float32)
    if not np.array_equal(got, want):
        sys.exit("unpack parity failed")


def check_dense(data, val_ids, use_ce):
    dev = data["molbits"].device
    anchors = val_ids[:SELFTEST_ANCHORS]
    built = build_x(data, torch.from_numpy(anchors.astype(np.int64)).to(dev), False, use_ce).cpu().numpy()
    worst = 0.0
    for row, anchor in enumerate(anchors):
        first = int(data["start"][anchor])
        stop = first + int(data["count"][anchor])
        code, fidx, lidx, val, ce = (data[key][first:stop].cpu().numpy() for key in ("code", "fidx", "lidx", "val", "ce"))
        binned = [(int(code[i]), fidx[i], lidx[i], val[i], int(ce[i])) for i in range(stop - first)]
        want = dense_numpy(binned, data["mass_np"][anchor], ce=use_ce)
        worst = max(worst, float(np.abs(built[row] - want).max()))
    if worst > 1e-6:
        sys.exit(f"dense parity failed: max difference {worst}")
    print("dense parity ok", flush=True)


def tie_rr(s, valid):
    truth = s[:, :1]
    higher = ((s > truth) & valid).sum(1)
    equal = ((s == truth) & valid).sum(1)
    ranks = torch.arange(1, s.shape[1] + 1, device=s.device, dtype=torch.float64)
    gain = torch.where(ranks <= TOP_CUT, 1 / ranks, 0.0)
    cum = torch.cat([torch.zeros(1, device=s.device, dtype=torch.float64), gain.cumsum(0)])
    rr = (cum[higher + equal] - cum[higher]) / equal
    top1 = torch.where(higher == 0, 1 / equal.double(), 0.0)
    return rr, top1


@torch.no_grad()
def validate(model, data, val_ids, mode, use_ce):
    dev = data["molbits"].device
    model.eval()
    parts = {"rr": [], "top1": [], "random": []}
    for first in range(0, len(val_ids), VAL_CHUNK):
        a = torch.from_numpy(val_ids[first:first + VAL_CHUNK].astype(np.int64)).to(dev)
        cand = torch.cat([a[:, None], data["negs"][a].long()], 1)
        valid = cand >= 0
        s = v_net.scores(model, build_x(data, a, False, use_ce), unpack(data, cand.clamp(min=0)), mode)
        s = s.masked_fill(~valid, -math.inf)
        rr, top1 = tie_rr(s, valid)
        parts["rr"].append(rr.cpu().numpy())
        parts["top1"].append(top1.cpu().numpy())
        parts["random"].append(tie_rr(torch.zeros_like(s), valid)[0].cpu().numpy())
    model.train()
    rr, top1, random = (np.concatenate(parts[key]) for key in ("rr", "top1", "random"))
    is_e = data["grp"][val_ids] == 1
    mean = lambda v: float(v.mean()) if len(v) else math.nan
    return {"val_mrr_all": mean(rr), "val_mrr_N": mean(rr[~is_e]), "val_mrr_E": mean(rr[is_e]),
            "val_top1_N": mean(top1[~is_e]), "random_mrr": mean(random)}


def losses(model, data, a, cfg):
    dev = a.device
    h = model.spec_hidden(build_x(data, a, True, bool(cfg["ce"])))
    l_nce = torch.zeros((), device=dev)
    l_bce = torch.zeros((), device=dev)
    if cfg["nce"] > 0:
        sel = data["negs"][a].long()
        if cfg["nneg"] < sel.shape[1]:
            order = torch.rand(sel.shape, device=dev).argsort(1)[:, :cfg["nneg"]]
            sel = sel.gather(1, order)
        cand = torch.cat([a[:, None], sel], 1)
        cb = unpack(data, cand.clamp(min=0))
        cos = (model.spec_emb(h)[:, None] * model.mol_emb(cb)).sum(-1)
        logits = (cos * model.log_scale.exp().clamp(max=100)).masked_fill(cand < 0, -math.inf)
        l_nce = F.cross_entropy(logits, torch.zeros(a.shape[0], dtype=torch.long, device=dev))
    if cfg["bce"] > 0:
        l_bce = F.binary_cross_entropy_with_logits(model.bit_logits(h), unpack(data, a))
    return cfg["nce"] * l_nce + cfg["bce"] * l_bce, l_nce, l_bce


def write_log(path, rows):
    with open(path, "w") as fh:
        fh.write(",".join(LOG_FIELDS) + "\n")
        for row in rows:
            fh.write(",".join(f"{row[k]:.6g}" if isinstance(row[k], float) else str(row[k]) for k in LOG_FIELDS) + "\n")


def finite_or_none(v):
    return None if isinstance(v, float) and not math.isfinite(v) else v


def main(argv):
    args = parse_args(argv)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    cfg = dict(NET_CFG_DEFAULT)
    cfg.update({key: getattr(args, key) for key in TUNABLE})
    cfg["score"] = "emb" if cfg["nce"] > 0 else "bits"
    cfg["run"] = args.run
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = load_data(args.data, dev)

    train_ids = data["train_ids"].astype(np.int64)
    train_ids = train_ids[data["lc"][train_ids] < round(8 * args.frac)]
    pool_e = train_ids[data["grp"][train_ids] == 1]
    pool_n = train_ids[data["grp"][train_ids] != 1]
    if not len(train_ids):
        sys.exit("no train anchors")
    n_e = round(args.batch * args.e_share)
    if not len(pool_e):
        n_e = 0
    if not len(pool_n):
        n_e = args.batch
    val_ids = np.random.default_rng(args.seed + 1).permutation(data["val_ids"])[:args.val_n]
    if not len(val_ids):
        sys.exit("no val anchors")

    check_unpack(data)
    check_dense(data, val_ids, bool(cfg["ce"]))

    model = v_net.Net(cfg).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    run_dir = os.path.join(RUNS, args.run)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.csv")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    total = args.minutes * 60
    began = time.time()
    rows, sums, since, step = [], [0.0, 0.0, 0.0], 0, 0
    best, best_key, random_mrr = None, -math.inf, math.nan
    done = False
    while not done:
        elapsed = time.time() - began
        lr_t = args.lr * 0.5 * (1 + math.cos(math.pi * min(elapsed / total, 1.0))) + 2e-5
        for group in opt.param_groups:
            group["lr"] = lr_t
        picks = []
        if n_e:
            picks.append(rng.choice(pool_e, n_e))
        if args.batch - n_e:
            picks.append(rng.choice(pool_n, args.batch - n_e))
        a = torch.from_numpy(np.concatenate(picks)).to(dev)
        loss, l_nce, l_bce = losses(model, data, a, cfg)
        step += 1
        values = torch.stack([loss.detach(), l_nce.detach(), l_bce.detach()]).tolist()
        if not math.isfinite(values[0]):
            write_log(log_path, rows)
            print(f"NAN LOSS at step {step}", flush=True)
            sys.exit(3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sums = [s + v for s, v in zip(sums, values)]
        since += 1
        done = time.time() - began >= total
        if done or step % args.val_every == 0:
            metrics = validate(model, data, val_ids, cfg["score"], bool(cfg["ce"]))
            seconds = time.time() - began
            row = {"step": step, "seconds": seconds, "loss": sums[0] / since, "l_nce": sums[1] / since,
                   "l_bce": sums[2] / since, **metrics}
            random_mrr = row.pop("random_mrr")
            rows.append(row)
            write_log(log_path, rows)
            sums, since = [0.0, 0.0, 0.0], 0
            key = row["val_mrr_N"] if math.isfinite(row["val_mrr_N"]) else row["val_mrr_all"]
            if key > best_key:
                best, best_key = row, key
                v_net.save_run(model, cfg, run_dir)
            print(" ".join(f"{k} {row[k]:.4g}" if isinstance(row[k], float) else f"{k} {row[k]}" for k in LOG_FIELDS),
                  flush=True)

    if best is None:
        sys.exit("no finite validation score, nothing saved")
    seconds = time.time() - began
    summary = {"best_step": best["step"], "val_mrr_N": best["val_mrr_N"], "val_mrr_E": best["val_mrr_E"],
               "val_mrr_all": best["val_mrr_all"], "random_mrr": random_mrr, "steps": step, "steps_per_s": step / seconds,
               "train_anchors": int(len(train_ids)), "val_anchors": int(len(val_ids)), "minutes": seconds / 60,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0}
    save_json(os.path.join(run_dir, "val.json"), {k: finite_or_none(v) for k, v in summary.items()})
    print(f"done run {args.run} best val_mrr_N {best['val_mrr_N']:.4f} steps {step}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
