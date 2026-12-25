import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from v_contract import load_json, save_json


class Net(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.l1 = nn.Linear(cfg["d_in"], cfg["h1"])
        self.l2 = nn.Linear(cfg["h1"], cfg["h2"])
        self.bit = nn.Linear(cfg["h2"], cfg["nbits"])
        self.emb = nn.Linear(cfg["h2"], cfg["emb"])
        self.m1 = nn.Linear(cfg["nbits"], cfg["mol_h"])
        self.m2 = nn.Linear(cfg["mol_h"], cfg["emb"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def spec_hidden(self, x):
        return self.drop(F.relu(self.l2(self.drop(F.relu(self.l1(x))))))

    def spec_emb(self, h):
        return F.normalize(self.emb(h), dim=-1)

    def bit_logits(self, h):
        return self.bit(h)

    def mol_emb(self, bits_float):
        return F.normalize(self.m2(F.relu(self.m1(bits_float))), dim=-1)


def scores(model, x, cand_bits, mode):
    h = model.spec_hidden(x)
    if mode == "emb":
        return (model.spec_emb(h)[:, None, :] * model.mol_emb(cand_bits)).sum(-1)
    if mode == "bits":
        p = torch.sigmoid(model.bit_logits(h))[:, None, :]
        return (cand_bits * p).sum(-1) / (p.norm(dim=-1) * cand_bits.sum(-1).sqrt() + 1e-9)
    raise ValueError(f"unknown score mode {mode}")


def save_run(model, cfg, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    tmp = os.path.join(run_dir, "weights.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, os.path.join(run_dir, "weights.npz"))
    save_json(os.path.join(run_dir, "config.json"), cfg)


def load_run(run_dir, device="cpu"):
    cfg = load_json(os.path.join(run_dir, "config.json"))
    if cfg is None:
        raise FileNotFoundError(os.path.join(run_dir, "config.json"))
    model = Net(cfg)
    with np.load(os.path.join(run_dir, "weights.npz")) as z:
        state = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, cfg
