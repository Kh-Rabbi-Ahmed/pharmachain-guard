import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import state
from .config import WIN


class Ctx:
    pass


def order_date(d, mode):
    ok = d.po_date.notna() & (d.po_date < d.sched)
    lead = (d.sched - d.po_date).dt.days
    if mode == 'default':
        fb = d.sched - pd.to_timedelta(state.MED_LEAD, unit='D')
    elif mode.startswith('minus'):
        fb = d.sched - pd.to_timedelta(int(mode[5:]), unit='D')
    elif mode == 'vendor_median':
        vm = lead[lead > 0].groupby(d.vendor).median()
        fb = d.sched - pd.to_timedelta(d.vendor.map(vm).fillna(state.MED_LEAD), unit='D')
    elif mode == 'pq_date':
        fb = d.pq_date.where(d.pq_date.notna() & (d.pq_date < d.sched), d.sched - pd.to_timedelta(state.MED_LEAD, unit='D'))
    else:
        raise ValueError(mode)
    return (d.po_date.where(ok, fb), ok)


def build_ctx(ref_mode='default', K=10, subset=None, grouped=False, split_q=(0.6, 0.8, 1.0), verbose=False):
    c = Ctx()
    d = state.df0.copy()
    ref, ok = order_date(d, ref_mode)
    d['ref'] = ref
    d['po_known'] = ok
    if subset == 'recorded':
        d = d[d.po_known].copy()
    d = d.sort_values('ref').reset_index(drop=True)
    c.df = d
    n = len(d)
    a, b, e = split_q
    t1, t2 = (d.ref.quantile(a), d.ref.quantile(b))
    tend = d.ref.quantile(e) if e < 1 else d.ref.max() + pd.Timedelta(days=1)
    key = d.ref.groupby(d.po).transform('min') if grouped else d.ref
    is_tr = (key < t1) & (d.deliv < t1)
    is_va = (key >= t1) & (key < t2) & (d.deliv < t2)
    is_te = (key >= t2) & (key < tend)
    c.tr, c.va, c.te = [np.where(m)[0] for m in (is_tr, is_va, is_te)]
    tr, va, te = (c.tr, c.va, c.te)
    lo_, hi_ = np.percentile(d.delay.iloc[tr], [1, 99])
    d['delay_w'] = d.delay.clip(lo_, hi_)
    d['tard'] = d.delay.clip(lower=0)
    c.p0 = float(d.late.iloc[tr].mean())
    c.m0 = float(d.delay_w.iloc[tr].mean())
    c.s0 = float(d.delay_w.iloc[tr].std())
    ref_ns = d.ref.values.astype('datetime64[ns]').astype('int64')
    dlv_ns = d.deliv.values.astype('datetime64[ns]').astype('int64')
    c.ref_ns, c.dlv_ns = (ref_ns, dlv_ns)
    WIN_NS = int(WIN * 86400000000000.0)
    late = d.late.values
    dw = d.delay_w.values
    p0, m0, s0 = (c.p0, c.m0, c.s0)

    def hist_feats(keys, k=5):
        out = np.zeros((n, 3), np.float32)
        for g, idx in pd.Series(np.arange(n)).groupby(keys).indices.items():
            o = idx[np.argsort(dlv_ns[idx])]
            dd = dlv_ns[o]
            cl = np.concatenate([[0], np.cumsum(late[o])])
            cd = np.concatenate([[0], np.cumsum(dw[o])])
            hi = np.searchsorted(dd, ref_ns[idx], side='left')
            lo = np.searchsorted(dd, ref_ns[idx] - WIN_NS, side='left')
            m = hi - lo
            out[idx, 0] = np.log1p(m)
            out[idx, 1] = (cl[hi] - cl[lo] + k * p0) / (m + k)
            out[idx, 2] = (cd[hi] - cd[lo] + k * m0) / (m + k)
        return out
    lane = (d.vendor + '|' + d.country).values
    H = np.concatenate([hist_feats(d.vendor.values), hist_feats(d.country.values), hist_feats(d.site.values), hist_feats(lane)], 1)
    lq = np.log1p(d.qty.fillna(d.qty.median()).values)
    lq_m, lq_s = (lq[tr].mean(), lq[tr].std() + 1e-09)
    SEQ = np.zeros((n, K, 5), np.float32)
    for g, idx in pd.Series(np.arange(n)).groupby(d.vendor.values).indices.items():
        o = idx[np.argsort(dlv_ns[idx])]
        dd = dlv_ns[o]
        hi = np.searchsorted(dd, ref_ns[idx], side='left')
        for i, h in zip(idx, hi):
            sel = o[max(0, h - K):h]
            L = len(sel)
            if L == 0:
                continue
            SEQ[i, K - L:, 0] = late[sel]
            SEQ[i, K - L:, 1] = (dw[sel] - m0) / s0
            SEQ[i, K - L:, 2] = (lq[sel] - lq_m) / lq_s
            SEQ[i, K - L:, 3] = np.clip((ref_ns[i] - dlv_ns[sel]) / 86400000000000.0 / 365, 0, 3) / 3
            SEQ[i, K - L:, 4] = 1

    def rare(s, minc=30):
        vc = s.iloc[tr].value_counts()
        keep = set(vc[vc >= minc].index)
        return s.where(s.isin(keep), 'other')
    CATS = ['country', 'managed_by', 'fulfill_via', 'inco', 'mode', 'group', 'subclass', 'form', 'first_line', 'vendor', 'site']
    cat_df = pd.get_dummies(pd.concat([rare(d[x]).rename(x) for x in CATS], axis=1), dtype=np.float32)
    lead = (d.sched - d.ref).dt.days.clip(0, 365).astype(float)
    mon = d.sched.dt.month.values
    num = pd.DataFrame({'log_qty': lq, 'log_value': np.log1p(d.value.fillna(d.value.median()).clip(lower=0)), 'log_unit_price': np.log1p(d.unit_price.fillna(d.unit_price.median()).clip(lower=0)), 'planned_lead_days': lead, 'month_sin': np.sin(2 * np.pi * mon / 12), 'month_cos': np.cos(2 * np.pi * mon / 12)})
    sc_ = StandardScaler().fit(num.iloc[tr])
    numz = np.clip(sc_.transform(num), *np.percentile(sc_.transform(num.iloc[tr]), [0.5, 99.5], axis=0)).astype(np.float32)
    Xs = np.concatenate([numz, cat_df.values], 1).astype(np.float32)
    hsc = StandardScaler().fit(H[tr])
    Hz = hsc.transform(H).astype(np.float32)
    Xh = np.concatenate([Xs, Hz], 1)
    flat = SEQ.reshape(n, -1)
    fsc = StandardScaler().fit(flat[tr])
    Fz = fsc.transform(flat).astype(np.float32)
    c.Xs, c.Xh, c.SEQ, c.H = (Xs, Xh, SEQ, H)
    c.FEAT = {'s': Xs, 'h': Xh, 'sK': np.concatenate([Xs, Fz], 1), 'hK': np.concatenate([Xh, Fz], 1)}
    node_types = ['country', 'vendor', 'site']
    cats = {t: sorted(d[t].iloc[tr].unique()) for t in node_types}
    offs = {}
    nn_ = 0
    for t in node_types:
        offs[t] = nn_
        nn_ += len(cats[t]) + 1
    idmap = {t: {x: i for i, x in enumerate(cats[t])} for t in node_types}
    NID = np.stack([[offs[t] + idmap[t].get(x, len(cats[t])) for x in d[t].values] for t in node_types], 1).astype(np.int64)
    A = np.zeros((nn_, nn_), np.float32)
    for i in tr:
        c1, v1, s1 = NID[i]
        for p_, q_ in ((c1, v1), (c1, s1), (v1, s1)):
            A[p_, q_] += 1
            A[q_, p_] += 1
    A += np.eye(nn_, dtype=np.float32)
    A = A / A.sum(1, keepdims=True)
    c.NID, c.A, c.NN = (NID, A, nn_)
    NA = np.zeros((nn_, 3), np.float32)
    cnt = np.zeros(nn_)
    sl = np.zeros(nn_)
    sd_ = np.zeros(nn_)
    for j in range(3):
        np.add.at(cnt, NID[tr, j], 1)
        np.add.at(sl, NID[tr, j], late[tr])
        np.add.at(sd_, NID[tr, j], dw[tr])
    NA[:, 0] = np.log1p(cnt)
    NA[:, 1] = (sl + 5 * p0) / (cnt + 5)
    NA[:, 2] = ((sd_ + 5 * m0) / (cnt + 5) - m0) / s0
    c.NA = NA
    c.y_reg = dw
    c.late = late
    if verbose:
        print('ctx', ref_mode, K, subset, grouped, split_q, '| train/val/test', len(tr), len(va), len(te), '| feats', Xs.shape[1], Xh.shape[1], c.FEAT['hK'].shape[1])
    return c


def prepare_base(verbose=True):
    state.BASE = build_ctx(verbose=verbose)
    state.R['base_split'] = {'train': int(len(state.BASE.tr)), 'val': int(len(state.BASE.va)), 'test': int(len(state.BASE.te))}
    return state.BASE
