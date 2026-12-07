from .. import state
from ..config import CFG, SEEDS
from ..context import build_ctx
from ..evaluation import row_from
from ..metrics import reg_m, summ
from ..neural import nn_fitpred
from ..state import experiment, tocsv
from ..tabular import P_, tab_fit


@experiment('Rolling-origin evaluation')
def rolling_origin():
    rows = []
    origins = [(0.5, 0.6, 0.75), (0.6, 0.7, 0.85), (0.75, 0.85, 1.0)]
    for oq in origins:
        c = build_ctx(split_q=oq)
        t0 = c.df.ref.iloc[c.te[0]].date() if len(c.te) else None
        for label, kind, fs in [('xgb_static', 'xgb', 's'), ('xgb_hist', 'xgb', 'h'), ('logistic_hist', 'logistic', 'h'), ('full', 'nn', None), ('mlp_hist', 'nn', None)]:
            for task in ['reg', 'clf']:
                if kind == 'logistic' and task == 'reg':
                    continue
                rs = []
                for s in SEEDS:
                    if kind == 'nn':
                        _pv, pt, _m = nn_fitpred(c, CFG[label], task, s)
                    else:
                        _pv, pt, _m = tab_fit(c, kind, task, c.FEAT[fs], s, P_(f"{kind}|{task}|{('hist' if fs == 'h' else 'static')}"))
                    rs.append(row_from(c, task, pt))
                rows.append(dict(origin=str(oq), test_start=str(t0), n_train=len(c.tr), n_test=len(c.te), model=label, task=task, **summ(rs)))
        tocsv('r5_rolling_origin', rows)


@experiment('Order-date robustness and purchase-order grouped split')
def order_date_robustness():
    rows = []
    settings = [('default', {}), ('recorded_order_date_only', dict(subset='recorded')), ('minus60', dict(ref_mode='minus60')), ('minus150', dict(ref_mode='minus150')), ('vendor_median_lead', dict(ref_mode='vendor_median')), ('pq_date', dict(ref_mode='pq_date')), ('grouped_by_PO', dict(grouped=True))]
    for label, kw in settings:
        c = build_ctx(**kw, verbose=True)
        for mlabel, kind, fs in [('xgb_hist', 'xgb', 'h'), ('logistic_hist', 'logistic', 'h'), ('full', 'nn', None), ('mlp_hist', 'nn', None)]:
            for task in ['reg', 'clf']:
                if kind == 'logistic' and task == 'reg':
                    continue
                rs = []
                for s in SEEDS:
                    if kind == 'nn':
                        _pv, pt, _m = nn_fitpred(c, CFG[mlabel], task, s)
                    else:
                        _pv, pt, _m = tab_fit(c, kind, task, c.FEAT[fs], s, P_(f'{kind}|{task}|hist'))
                    rs.append(row_from(c, task, pt))
                rows.append(dict(setting=label, n_train=len(c.tr), n_val=len(c.va), n_test=len(c.te), late_prev_test=float(c.late[c.te].mean()), model=mlabel, task=task, **summ(rs)))
        tocsv('r2_order_date_robustness', rows)


@experiment('Target definitions')
def target_definitions():
    c = state.BASE
    rows = []
    noearly = c.tr[c.df.delay.values[c.tr] >= 0]
    for mlabel, kind in [('xgb_hist', 'xgb'), ('full', 'nn')]:
        for tgt, ti in [('delay_w', None), ('delay', None), ('tard', None), ('delay_w', noearly)]:
            rs = []
            for s in SEEDS:
                if kind == 'nn':
                    _pv, pt, _m = nn_fitpred(c, CFG[mlabel], 'reg', s, target=tgt, tr_idx=ti)
                else:
                    _pv, pt, _m = tab_fit(c, 'xgb', 'reg', c.FEAT['h'], s, P_('xgb|reg|hist'), tgt, ti)
                rs.append({**{'on_' + k: v for k, v in row_from(c, 'reg', pt, tgt).items()}, **{'rawdelay_' + k: v for k, v in reg_m(c.df.delay.values[c.te], pt).items()}})
            rows.append(dict(model=mlabel, train_target=tgt + (' (early deliveries removed)' if ti is not None else ''), **summ(rs)))
    tocsv('r3_targets', rows)
