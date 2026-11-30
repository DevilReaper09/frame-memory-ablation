"""Project NBT frozen architecture; source pin fbc95a00214495c6532e2850ecd5d584da4b8a48a47f38146864847483b53cb6."""
import numpy as np
import torch
import torch.nn as nn

BMAX = 10

FMAX = 2000

NPAIR = 8

def prepare(e, idx):
    """Frames after binding as padded arrays. Returns None if the goal cube or containers are never seen."""
    idx = np.sort(np.asarray(idx))
    goalp, static, t_bind = None, np.zeros((0, 2)), None
    seq = []  # (t, W)
    for i in idx:
        cb, W = e["col"][i], e["white"][i]
        if goalp is None:
            if cb is not None:
                goalp, static = cb, W
            continue
        if len(static) and len(W):
            W = W[np.hypot(W[:, None, 0] - static[None, :, 0], W[:, None, 1] - static[None, :, 1]).min(1) > 2.0]
        if len(W) == 0:
            continue
        if not seq and len(W) < 2:
            continue
        seq.append((i, W[:BMAX]))
    if goalp is None or not seq:
        return None
    seq = seq[-FMAX + 1:] if len(seq) > FMAX - 1 else seq
    T = len(e["stream"])
    seq.append((T, e["cands"][:BMAX]))  # final step: onto the query candidates (static objects included)
    n = len(seq)
    X = np.zeros((n, BMAX, 2), np.float32)
    M = np.zeros((n, BMAX), bool)
    t = np.zeros(n, np.float32)
    for k, (i, W) in enumerate(seq):
        X[k, :len(W)] = W / 64
        M[k, :len(W)] = True
        t[k] = i / 100
    return dict(X=X, M=M, t=t, g=np.asarray(goalp, np.float32) / 64, n=n, y=int(e["label"]))

def collate(items):
    B = len(items)
    F = max(it["n"] for it in items)
    X = np.zeros((B, F, BMAX, 2), np.float32)
    M = np.zeros((B, F, BMAX), bool)
    t = np.zeros((B, F), np.float32)
    last = np.zeros(B, np.int64)
    for b, it in enumerate(items):
        X[b, :it["n"]], M[b, :it["n"]], t[b, :it["n"]] = it["X"], it["M"], it["t"]
        last[b] = it["n"] - 1
    g = np.stack([it["g"] for it in items])
    y = np.array([it["y"] for it in items])
    tt = torch.from_numpy
    return dict(X=tt(X), M=tt(M), t=tt(t), g=tt(g), y=tt(y), last=tt(last), F=F)

class NBT(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.init = nn.Sequential(nn.Linear(4, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.pair = nn.Sequential(nn.Linear(NPAIR, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, d):
        X, M, t = d["X"], d["M"], d["t"]
        B, F = X.shape[:2]
        # initial belief over the first frame's blobs
        dv = X[:, 0] - d["g"][:, None]
        f0 = torch.cat([dv, dv.norm(dim=-1, keepdim=True), M[:, 0].float().sum(-1, keepdim=True)[:, :, None].expand(-1, BMAX, 1) / BMAX], -1)
        lb = torch.log_softmax(self.init(f0).squeeze(-1).masked_fill(~M[:, 0], -1e9), -1)
        vel = torch.zeros(B, BMAX, 2)  # belief-free per-blob velocity estimate: displacement to nearest previous blob
        out = lb.clone()
        for k in range(1, F):
            active = k <= d["last"]
            P, Q = X[:, k - 1], X[:, k]
            gap = (t[:, k] - t[:, k - 1]).clamp(min=0)[:, None, None, None].expand(-1, BMAX, BMAX, 1)
            diff = Q[:, None] - P[:, :, None]  # (B, i, j, 2)
            pred = Q[:, None] - (P + vel * gap[:, :, :1, 0].clamp(max=5))[:, :, None]
            nP = M[:, k - 1].float().sum(-1)[:, None, None, None].expand(-1, BMAX, BMAX, 1) / BMAX
            nQ = M[:, k].float().sum(-1)[:, None, None, None].expand(-1, BMAX, BMAX, 1) / BMAX
            feat = torch.cat([diff * 10, diff.norm(dim=-1, keepdim=True) * 10, pred.norm(dim=-1, keepdim=True) * 10, gap, nP, nQ,
                              vel.norm(dim=-1)[:, :, None, None].expand(-1, BMAX, BMAX, 1) * 10], -1)
            logA = torch.log_softmax(self.pair(feat).squeeze(-1).masked_fill(~M[:, k][:, None], -1e9), -1)
            new = torch.logsumexp(lb[:, :, None] + logA.masked_fill(~M[:, k - 1][:, :, None], -1e9), 1)
            new = new.masked_fill(~M[:, k], -1e9)
            # velocity: displacement of each new blob from its nearest previous blob, per unit time
            dist = (Q[:, :, None] - P[:, None]).norm(dim=-1).masked_fill(~M[:, k - 1][:, None], 1e9)
            j = dist.argmin(-1)
            disp = Q - torch.gather(P, 1, j[..., None].expand(-1, -1, 2))
            nv = disp / (t[:, k] - t[:, k - 1]).clamp(min=1e-2)[:, None, None]
            a = active[:, None]
            lb = torch.where(a, new, lb)
            vel = torch.where(a[..., None], nv, vel)
            out = torch.where(a, new, out)
        return out
