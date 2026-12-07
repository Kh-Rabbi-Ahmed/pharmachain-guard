import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import BS, MAXEP, PAT
from .tabular import ycol


class Net(nn.Module):

    def __init__(s, c, g, t, raw, n_raw, enc='gru', gattr=False, emb=16, h=64, drop=0.3):
        super().__init__()
        s.g, s.t, s.raw, s.enc, s.gattr = (g, t, raw, enc, gattr)
        s.register_buffer('A', torch.tensor(c.A))
        s.register_buffer('NA', torch.tensor(c.NA))
        if g:
            s.E = nn.Embedding(c.NN, emb)
            ein = emb + (3 if gattr else 0)
            s.g1 = nn.Linear(2 * ein, h)
            s.g2 = nn.Linear(2 * h, h)
        if t:
            if enc == 'gru':
                s.rnn = nn.GRU(5, h, batch_first=True)
            elif enc == 'lstm':
                s.rnn = nn.LSTM(5, h, batch_first=True)
            elif enc == 'tcn':
                s.c1 = nn.Conv1d(5, h, 3, padding=1)
                s.c2 = nn.Conv1d(h, h, 3, padding=2, dilation=2)
            elif enc == 'meanpool':
                s.mp = nn.Linear(5, h)
        din = (3 * h if g else 0) + (h if t else 0) + (n_raw if raw else 0)
        s.head = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(s, xr, seq, nid):
        parts = []
        if s.g:
            E = s.E.weight
            if s.gattr:
                E = torch.cat([E, s.NA], 1)
            Hh = torch.relu(s.g1(torch.cat([E, s.A @ E], 1)))
            Hh = torch.relu(s.g2(torch.cat([Hh, s.A @ Hh], 1)))
            parts.append(Hh[nid].reshape(len(nid), -1))
        if s.t:
            if s.enc == 'gru':
                parts.append(s.rnn(seq)[1][-1])
            elif s.enc == 'lstm':
                parts.append(s.rnn(seq)[1][0][-1])
            elif s.enc == 'tcn':
                z = torch.relu(s.c2(torch.relu(s.c1(seq.transpose(1, 2)))))
                parts.append(z.max(dim=2).values)
            else:
                m = seq[:, :, 4:5]
                z = (seq * m).sum(1) / m.sum(1).clamp(min=1)
                parts.append(torch.relu(s.mp(z)))
        if s.raw:
            parts.append(xr)
        return s.head(torch.cat(parts, -1)).squeeze(-1)


def tens(c, X, idx):
    return (torch.tensor(X[idx]), torch.tensor(c.SEQ[idx]), torch.tensor(c.NID[idx]))


def nn_predict(c, model, X, idx):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            out.append(model(*tens(c, X, idx[i:i + 2048])).numpy())
    return np.concatenate(out)


def nn_fitpred(c, cfg, task, seed, target=None, tr_idx=None):
    X = c.FEAT[cfg['f']]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ti = c.tr if tr_idx is None else tr_idx
    model = Net(c, cfg['g'], cfg['t'], cfg['raw'], X.shape[1], cfg.get('enc', 'gru'), cfg.get('gattr', False), h=cfg.get('h', 64), drop=cfg.get('drop', 0.3))
    opt = torch.optim.Adam(model.parameters(), cfg.get('lr', 0.001))
    if task == 'reg':
        yv = ycol(c, target or 'delay_w')
        mu, sd = (float(yv[ti].mean()), float(pd.Series(yv[ti]).std()))
        y = ((yv - mu) / sd).astype(np.float32)
        lf = lambda o, t_: ((o - t_) ** 2).mean()
    else:
        y = c.late.astype(np.float32)
        pw = torch.tensor((1 - c.p0) / c.p0, dtype=torch.float32)
        lf = lambda o, t_: nn.functional.binary_cross_entropy_with_logits(o, t_, pos_weight=pw)
    yt = torch.tensor(y)
    best, bs, bad = (1000000000.0, None, 0)
    for ep in range(MAXEP):
        model.train()
        perm = rng.permutation(ti)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            l = lf(model(*tens(c, X, b)), yt[b])
            l.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(lf(model(*tens(c, X, c.va)), yt[c.va]).item())
        if vl < best - 1e-05:
            best, bs, bad = (vl, copy.deepcopy(model.state_dict()), 0)
        else:
            bad += 1
            if bad >= PAT:
                break
    model.load_state_dict(bs)
    model.eval()
    pv, pt = (nn_predict(c, model, X, c.va), nn_predict(c, model, X, c.te))
    if task == 'reg':
        model.mu, model.sd = (mu, sd)
    if task == 'reg':
        pv, pt = (pv * sd + mu, pt * sd + mu)
    else:
        pv, pt = (1 / (1 + np.exp(-pv)), 1 / (1 + np.exp(-pt)))
    return (pv, pt, model)
