import copy
import json
import time

import numpy as np
from scipy.stats import norm
import torch

from .chain import chain_head, chain_ok, kd, rechain, sha
from .conformal import q_hi
from .evaluation import model_digest


def input_digests(c, idx, fs='s'):
    return [sha(c.FEAT[fs][i].astype(np.float32).tobytes() + c.SEQ[i].astype(np.float32).tobytes() + c.NID[i].tobytes()) for i in idx]
fin = lambda sc_: 's' if sc_.kind == 'nn' else sc_.fs


class Scorer:

    def __init__(s, c, kind, model, fs=None):
        s.c, s.kind, s.model, s.fs = (c, kind, model, fs)

    def digest(s):
        return model_digest(s.model)

    def predict(s, idx, dtype='float32', threads=None, perturb=None):
        c = s.c
        if s.kind == 'nn':
            if threads:
                torch.set_num_threads(threads)
            X = c.FEAT['s'][idx].copy()
            SQ = c.SEQ[idx].copy()
            if perturb is not None:
                X = perturb(X)
            m = s.model if dtype == 'float32' else copy.deepcopy(s.model).double()
            dt = torch.float32 if dtype == 'float32' else torch.float64
            m.eval()
            with torch.no_grad():
                o = m(torch.tensor(X, dtype=dt), torch.tensor(SQ, dtype=dt), torch.tensor(c.NID[idx])).numpy()
            return o * s.model.sd + s.model.mu
        X = c.FEAT[s.fs][idx].copy()
        if perturb is not None:
            X = perturb(X)
        return s.model.predict(X)


def calib_state(c, pv, alpha=0.1):
    res = c.y_reg[c.va] - pv
    return dict(q=q_hi(np.abs(res), alpha), sd=float(res.std()), pool=sha(np.ascontiguousarray(res, dtype=np.float64).tobytes()), n=int(len(res)))


def ip(pred, k):
    return (pred - k['q'], pred + k['q'], float(1 - norm.cdf((0 - pred) / k['sd'])))


def commit(c, sc_, idx, k, anchor0='0' * 64):
    md = sc_.digest()
    preds = sc_.predict(idx)
    ids = input_digests(c, idx, fin(sc_))
    kdig = kd(k)
    recs = []
    prev = anchor0
    for j, (i, p, d_) in enumerate(zip(idx, preds, ids)):
        lo, hi, pl = ip(p, k)
        body = dict(i=j, pred=round(float(p), 5), lo=round(float(lo), 5), hi=round(float(hi), 5), p_late=round(pl, 6), input=d_, model=md, kappa=kdig)
        h = sha((prev + json.dumps(body, sort_keys=True)).encode())
        recs.append(dict(body=body, hash=h))
        prev = h
    return (recs, prev)


def replay(c, recs, sc_, idx, k, perturb=None, tol=0.001):
    md = sc_.digest()
    preds = sc_.predict(idx, perturb=perturb)
    kdig = kd(k)
    bad = []
    if perturb is None:
        ids = input_digests(c, idx, fin(sc_))
    else:
        X2 = perturb(c.FEAT[fin(sc_)][idx].copy())
        ids = [sha(X2[j].astype(np.float32).tobytes() + c.SEQ[i].astype(np.float32).tobytes() + c.NID[i].tobytes()) for j, i in enumerate(idx)]
    for r, p, d_ in zip(recs, preds, ids):
        b = r['body']
        lo, hi, pl = ip(p, k)
        if b['input'] != d_ or b['model'] != md or b['kappa'] != kdig or (abs(b['pred'] - p) > tol) or (abs(b['lo'] - lo) > tol) or (abs(b['hi'] - hi) > tol) or (abs(b['p_late'] - pl) > 0.0001):
            bad.append(b['i'])
    return bad


def run_audit(c, label, sc_, pv, rows, timing):
    idx = c.te
    k = calib_state(c, pv)
    t0 = time.perf_counter()
    recs, head = commit(c, sc_, idx, k)
    t_commit = (time.perf_counter() - t0) / len(idx) * 1000000.0
    N = len(recs)
    tam = list(range(0, N, 10))
    ts = set(tam)
    t0 = time.perf_counter()
    ok = chain_ok(recs)
    t_chain = (time.perf_counter() - t0) / N * 1000000.0
    t0 = time.perf_counter()
    bad0 = replay(c, recs, sc_, idx, k)
    t_replay = (time.perf_counter() - t0) / N * 1000000.0
    timing.append(dict(model=label, n_records=N, commit_us_per_record=t_commit, chain_verify_us_per_record=t_chain, replay_us_per_record_incl_interval_prob=t_replay, clean_chain_ok=ok, clean_replay_flags=len(bad0)))

    def rec_case(name, mut, rep_kw=None, rep_sc=None, rep_k=None, truncated=False, glob=False):
        R_ = copy.deepcopy(recs)
        mut(R_)
        ca = not chain_ok(R_)
        anchored = chain_head(R_) != head or len(R_) != N
        ts_ = set(range(N)) if glob else ts
        bad = set(replay(c, R_, rep_sc or sc_, idx[:len(R_)], rep_k or k, **rep_kw or {}))
        rows.append(dict(model=label, scenario=name, n_records_affected=len(ts_), chain_alone_detects=bool(ca), anchored_head_detects=bool(anchored), replay_flags_affected=int(len(bad & ts_)), replay_false_flags=int(len(bad - ts_))))

    def edit(field, delta, rc):

        def f(R_):
            for i in tam:
                R_[i]['body'][field] = round(R_[i]['body'][field] + delta, 5)
            if rc:
                rechain(R_)
        return f
    rec_case('edit score (chain not recomputed)', edit('pred', 5, False))
    rec_case('edit score and recompute chain', edit('pred', 5, True))
    rec_case('edit interval bound and recompute chain', edit('hi', 20, True))
    rec_case('edit probability and recompute chain', edit('p_late', 0.2, True))
    tamset = np.array(tam)

    def poison(X):
        X = X.copy()
        X[tamset] += 3.0
        return X
    rec_case('poisoned inputs, log untouched', lambda R_: None, rep_kw=dict(perturb=poison))
    if sc_.kind == 'nn':
        m2 = copy.deepcopy(sc_.model)
        with torch.no_grad():
            m2.head[-1].weight.mul_(1.5)
        sc2 = Scorer(c, 'nn', m2)
    else:

        class _Shift:

            def __init__(s, m):
                s.m = m

            def predict(s, X):
                return s.m.predict(X) + 3.0

            def stub_digest(s):
                return 'altered-' + model_digest(s.m)
        sc2 = Scorer(c, 'xgb', _Shift(sc_.model), sc_.fs)
    rec_case('altered model weights, log untouched', lambda R_: None, rep_sc=sc2, glob=True)
    rec_case('altered calibration state, log untouched', lambda R_: None, rep_k=dict(k, q=k['q'] * 0.5), glob=True)

    def trunc(R_):
        del R_[int(N * 0.9):]
    rec_case('truncation of the last 10% of records', trunc, truncated=True)
