import json

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.metrics import brier_score_loss

from .. import state
from ..config import CFG, OUT, SEEDS, WIN
from ..context import build_ctx
from ..metrics import ece, summ
from ..neural import nn_fitpred
from ..state import experiment, tocsv
from ..tabular import P_, tab_fit


lg = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / np.clip(1 - p, 1e-06, 1))


def pool_idx(c, i):
    W = int(WIN * 86400000000000.0)
    nv = len(c.va)
    vt_dl = np.concatenate([c.dlv_ns[c.va], c.dlv_ns[c.te]])
    r = c.ref_ns[c.te][i]
    m = (vt_dl < r) & (vt_dl >= r - W)
    m[nv + i:] = False
    return np.where(m)[0]


def platt_static(c, sv, st):
    m = LogisticRegression(C=1000000.0).fit(lg(sv).reshape(-1, 1), c.late[c.va])
    return m.predict_proba(lg(st).reshape(-1, 1))[:, 1]


def platt_roll(c, sv, st):
    nv = len(c.va)
    s_all = lg(np.concatenate([sv, st]))
    y_all = np.concatenate([c.late[c.va], c.late[c.te]])
    out = np.zeros(len(c.te))
    for i in range(len(c.te)):
        p = pool_idx(c, i)
        p = p if len(p) >= 50 and y_all[p].sum() >= 3 and ((1 - y_all[p]).sum() >= 3) else np.arange(nv)
        out[i] = LogisticRegression(C=1000000.0).fit(s_all[p].reshape(-1, 1), y_all[p]).predict_proba(s_all[nv + i].reshape(1, -1))[0, 1]
    return out


def pq(p, y):
    p = np.clip(p, 1e-06, 1 - 1e-06)
    return dict(Brier=float(brier_score_loss(y, p)), ECE=ece(p, y), PRAUC=float(average_precision_score(y, p)), MeanPred=float(p.mean()))


@experiment('Purchase-order diagnostics for the grouped split')
def po_diagnostics():
    d = state.BASE.df.copy()
    part = np.full(len(d), 'purged', dtype=object)
    part[state.BASE.tr] = 'train'
    part[state.BASE.va] = 'val'
    part[state.BASE.te] = 'test'
    d['part'] = part
    sizes = d.groupby('po').size()
    nunq = d.po.nunique()
    mixed = d[d.part != 'purged'].groupby('po').part.nunique()
    straddle = int((mixed > 1).sum())
    lines_in_straddle = int(d[d.po.isin(mixed[mixed > 1].index) & (d.part != 'purged')].shape[0])
    multi = d.groupby('po').ref.nunique()
    out = dict(lines=len(d), distinct_po_ids=int(nunq), po_missing_or_unknown_lines=int((d.po == 'unknown').sum()), max_lines_per_po=int(sizes.max()), median_lines_per_po=float(sizes.median()), share_lines_in_multiline_po=float((d.po.map(sizes) > 1).mean()), po_with_lines_in_more_than_one_partition=straddle, lines_in_those_po=lines_in_straddle, po_with_more_than_one_distinct_order_date=int((multi > 1).sum()))
    print(json.dumps(out, indent=1))
    json.dump(out, open(f'{OUT}/x1_po_diagnostics.json', 'w'), indent=1)
    cg = build_ctx(grouped=True)
    out2 = dict(default_split=[len(state.BASE.tr), len(state.BASE.va), len(state.BASE.te)], grouped_split=[len(cg.tr), len(cg.va), len(cg.te)], same_index_sets=bool(all((np.array_equal(a, b) for a, b in [(state.BASE.tr, cg.tr), (state.BASE.va, cg.va), (state.BASE.te, cg.te)]))))
    print(out2)
    json.dump(out2, open(f'{OUT}/x1_grouped_split_check.json', 'w'), indent=1)


@experiment('Probability calibration with Platt scaling')
def probability_calibration():
    c = state.BASE
    yt = c.late[c.te]
    rows = []
    for label, kind, fs, has_reg in [('PharmaChain-Guard (full)', 'nn', None, True), ('XGBoost + history', 'xgb', 'h', True), ('Logistic + history', 'logistic', 'h', False)]:
        acc = {}
        for s in SEEDS:
            if kind == 'nn':
                sv, st, _m = nn_fitpred(c, CFG['full'], 'clf', s)
            else:
                sv, st, _m = tab_fit(c, kind, 'clf', c.FEAT[fs], s, P_(f'{kind}|clf|hist'))
            acc.setdefault('raw', []).append(pq(st, yt))
            acc.setdefault('Platt static', []).append(pq(platt_static(c, sv, st), yt))
            acc.setdefault('Platt rolling', []).append(pq(platt_roll(c, sv, st), yt))
            if has_reg:
                if kind == 'nn':
                    rv, rt, _m = nn_fitpred(c, CFG['full'], 'reg', s)
                else:
                    rv, rt, _m = tab_fit(c, 'xgb', 'reg', c.FEAT['h'], s, P_('xgb|reg|hist'))
                sd = np.std(c.y_reg[c.va] - rv)
                gv, gt = (1 - norm.cdf((0 - rv) / sd), 1 - norm.cdf((0 - rt) / sd))
                acc.setdefault('Regression Gaussian, rolling Platt', []).append(pq(platt_roll(c, gv, gt), yt))
                acc.setdefault('Regression Gaussian, raw', []).append(pq(gt, yt))
        for k, v in acc.items():
            rows.append(dict(model=label, method=k, **summ(v)))
        print(label, 'done', flush=True)
    d = tocsv('x2_probability_calibration', rows)
    print(d[['model', 'method', 'PRAUC', 'Brier', 'ECE', 'MeanPred']].round(3).to_string())
