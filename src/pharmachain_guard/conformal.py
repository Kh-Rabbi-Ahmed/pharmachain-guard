import numpy as np
from scipy.stats import norm
from scipy.stats import t as tdist
from sklearn.ensemble import HistGradientBoostingRegressor as HGR

from .config import WIN


def q_hi(res, a):
    n = len(res)
    return float(np.quantile(res, min(1, (1 - a) * (1 + 1 / n)), method='higher'))


def interval_sets(c, pv, pt, alpha=0.1):
    yv, yt = (c.y_reg[c.va], c.y_reg[c.te])
    W = int(WIN * 86400000000000.0)
    nv = len(c.va)
    res_all = np.abs(np.concatenate([yv - pv, yt - pt]))
    q0 = q_hi(res_all[:nv], alpha)
    vt_dl = np.concatenate([c.dlv_ns[c.va], c.dlv_ns[c.te]])
    rte = c.ref_ns[c.te]
    dte = c.dlv_ns[c.te]
    q = np.empty(len(pt))
    for i in range(len(pt)):
        m = (vt_dl < rte[i]) & (vt_dl >= rte[i] - W)
        m[nv + i:] = False
        p = np.where(m)[0]
        q[i] = q_hi(res_all[p], alpha) if len(p) >= 50 else q0
    out = {'static': (pt - q0, pt + q0), 'rolling': (pt - q, pt + q)}
    gamma, a_t = (0.005, alpha)
    lo = np.empty(len(pt))
    hi = np.empty(len(pt))
    pend = []
    rv = np.abs(yv - pv)
    for i in range(len(pt)):
        for j in [j for j in pend if dte[j] < rte[i]]:
            err = float(not lo[j] <= yt[j] <= hi[j])
            a_t = float(np.clip(a_t + gamma * (alpha - err), 0.001, 0.999))
            pend.remove(j)
        qa = q_hi(rv, a_t)
        lo[i], hi[i] = (pt[i] - qa, pt[i] + qa)
        pend.append(i)
    out['aci'] = (lo, hi)
    return out


def cqr_interval(c, seed, alpha=0.1):
    X = c.FEAT['h']
    y = c.y_reg
    kw = dict(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=20, random_state=seed)
    lo = HGR(loss='quantile', quantile=alpha / 2, **kw).fit(X[c.tr], y[c.tr])
    hi = HGR(loss='quantile', quantile=1 - alpha / 2, **kw).fit(X[c.tr], y[c.tr])
    s = np.maximum(lo.predict(X[c.va]) - y[c.va], y[c.va] - hi.predict(X[c.va]))
    q = q_hi(s, alpha)
    return (lo.predict(X[c.te]) - q, hi.predict(X[c.te]) + q)


def prob_sets(c, pv, pt, tau=0.0):
    rv = c.y_reg[c.va] - pv
    out = {'gaussian': 1 - norm.cdf((tau - pt) / rv.std())}
    nu, loc, scl = tdist.fit(rv)
    out['student_t'] = 1 - tdist.cdf((tau - pt - loc) / scl, nu)
    out['empirical'] = np.array([(rv > tau - p).mean() for p in pt])
    return out
