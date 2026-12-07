import numpy as np, json
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, average_precision_score
Z = np.load('results/calib_preds.npz')
yv, yt = (Z['y_reg_va'], Z['y_reg_te'])
cv, ct = (Z['y_clf_va'], Z['y_clf_te'])
wv, wt = (Z['w_va'], Z['w_te'])
THR = 12.0
W = 26


def conformal_static(rv, pv, pt, alpha):
    r = np.abs(rv - pv)
    n = len(r)
    q = np.quantile(r, min(1, (1 - alpha) * (1 + 1 / n)), method='higher')
    cov = np.mean(np.abs(yt - pt) <= q)
    return (cov, 2 * q)


def conformal_rolling(pv, pt, alpha, W=W):
    res_all = np.concatenate([np.abs(yv - pv), np.abs(yt - pt)])
    w_all = np.concatenate([wv, wt])
    cov = []
    wid = []
    for t in np.unique(wt):
        m = (w_all >= t - W) & (w_all < t) & (np.arange(len(w_all)) < len(wv) + np.searchsorted(wt, t))
        r = res_all[m]
        n = len(r)
        q = np.quantile(r, min(1, (1 - alpha) * (1 + 1 / n)), method='higher')
        idx = wt == t
        cov.append(np.abs(yt[idx] - pt[idx]) <= q)
        wid.append(np.full(idx.sum(), 2 * q))
    return (float(np.concatenate(cov).mean()), float(np.concatenate(wid).mean()))


def ece(p, y, bins=10):
    o = np.argsort(p)
    e = 0
    for b in np.array_split(o, bins):
        e += len(b) / len(p) * abs(p[b].mean() - y[b].mean())
    return e


def pm(p, y):
    p = np.clip(p, 1e-06, 1 - 1e-06)
    return dict(Brier=float(brier_score_loss(y, p)), ECE=float(ece(p, y)), LogLoss=float(log_loss(y, p)), MeanPred=float(p.mean()), Prev=float(y.mean()), PRAUC=float(average_precision_score(y, p)))
sig = lambda x: 1 / (1 + np.exp(-x))


def platt(sv, sc):
    m = LogisticRegression(C=1000000.0).fit(sv.reshape(-1, 1), cv)
    return m.predict_proba(sc.reshape(-1, 1))[:, 1]


def rolling_platt(sv, st, W=W):
    s_all = np.concatenate([sv, st])
    y_all = np.concatenate([cv, ct])
    w_all = np.concatenate([wv, wt])
    out = np.zeros(len(st))
    for t in np.unique(wt):
        m = (w_all >= t - W) & (w_all < t) & (np.arange(len(w_all)) < len(wv) + np.searchsorted(wt, t))
        idx = wt == t
        if y_all[m].sum() < 3:
            out[idx] = y_all[m].mean()
            continue
        lm = LogisticRegression(C=1000000.0).fit(s_all[m].reshape(-1, 1), y_all[m])
        out[idx] = lm.predict_proba(st[idx].reshape(-1, 1))[:, 1]
    return out
R = {'interval': {}, 'prob': {}}
fams = {'Linear regression': ('linear_reg', ['']), 'XGBoost': ('xgb_reg', ['']), 'PharmaChain-Guard (full)': ('full_reg', [str(i) for i in range(5)])}
cfam = {'Logistic regression': ('linear_clf', ['']), 'XGBoost': ('xgb_clf', ['']), 'PharmaChain-Guard (full)': ('full_clf', [str(i) for i in range(5)])}
for name, (k, ss) in fams.items():
    for a in (0.1, 0.2):
        rows = []
        for s in ss:
            pv, pt = (Z[f'{k}{s}_va'], Z[f'{k}{s}_te'])
            c1, w1 = conformal_static(yv, pv, pt, a)
            c2, w2 = conformal_rolling(pv, pt, a)
            rows.append([c1, w1, c2, w2])
        rows = np.array(rows)
        R['interval'][f'{name}|{a}'] = {'static_cov': rows[:, 0].mean().item(), 'static_w': rows[:, 1].mean().item(), 'roll_cov': rows[:, 2].mean().item(), 'roll_w': rows[:, 3].mean().item(), 'static_cov_sd': rows[:, 0].std().item(), 'roll_cov_sd': rows[:, 2].std().item()}
for name, (k, ss) in cfam.items():
    acc = {m: [] for m in ['raw', 'platt', 'rollplatt', 'gauss', 'rollgauss']}
    rk = {'Logistic regression': 'linear_reg', 'XGBoost': 'xgb_reg', 'PharmaChain-Guard (full)': 'full_reg'}[name]
    for i, s in enumerate(ss):
        sv, st = (Z[f'{k}{s}_va'], Z[f'{k}{s}_te'])
        if name != 'XGBoost':
            rawv, rawt = (sig(sv), sig(st))
            lv, lt = (sv, st)
        else:
            rawv, rawt = (sv, st)
            lv, lt = (np.log(np.clip(sv, 1e-06, 1 - 1e-06) / np.clip(1 - sv, 1e-06, 1)), np.log(np.clip(st, 1e-06, 1 - 1e-06) / np.clip(1 - st, 1e-06, 1)))
        acc['raw'].append(pm(rawt, ct))
        acc['platt'].append(pm(platt(lv, lt), ct))
        acc['rollplatt'].append(pm(rolling_platt(lv, lt), ct))
        pv, pt = (Z[f'{rk}{s}_va'], Z[f'{rk}{s}_te'])
        sd = np.std(yv - pv)
        gv, gt = (1 - norm.cdf((THR - pv) / sd), 1 - norm.cdf((THR - pt) / sd))
        acc['gauss'].append(pm(gt, ct))
        acc['rollgauss'].append(pm(rolling_platt(np.log(np.clip(gv, 1e-06, 1 - 1e-06) / np.clip(1 - gv, 1e-06, 1)), np.log(np.clip(gt, 1e-06, 1 - 1e-06) / np.clip(1 - gt, 1e-06, 1))), ct))
    R['prob'][name] = {m: {kk: float(np.mean([r[kk] for r in v])) for kk in v[0]} for m, v in acc.items()}
json.dump(R, open('results/calib_eval.json', 'w'), indent=1)
for k, v in R['interval'].items():
    print(k, {a: round(b, 3) for a, b in v.items()})
for n, d in R['prob'].items():
    print(n)
    for m, v in d.items():
        print('  ', m, {a: round(b, 4) for a, b in v.items()})
