import itertools

from sklearn.metrics import average_precision_score
from sklearn.metrics import r2_score

from .. import state
from ..config import CFG, QUICK, SEEDS
from ..context import build_ctx
from ..evaluation import fitpred, row_from
from ..metrics import summ
from ..neural import nn_fitpred
from ..state import R, experiment, tocsv
from ..tabular import P_, tab_fit, tab_tune


@experiment('Reproduction check of the principal models')
def reproduction_check():
    c = state.BASE
    rows = []
    for s in SEEDS[:2]:
        pv, pt, _m = fitpred(c, 'xgb', 'reg', s, X=c.FEAT['h'], params=P_('xgb|reg|hist'))
        rows.append(dict(model='xgb_hist', task='reg', seed=s, **row_from(c, 'reg', pt)))
        pv, pt, _m = fitpred(c, 'full', 'reg', s)
        rows.append(dict(model='full', task='reg', seed=s, **row_from(c, 'reg', pt)))
        pv, pt, _m = fitpred(c, 'full', 'clf', s)
        rows.append(dict(model='full', task='clf', seed=s, **row_from(c, 'clf', pt)))
    d = tocsv('r0_reproduction_check', rows)
    print(d.round(3).to_string())


@experiment('Tabular baselines with equal history inputs')
def equal_history_tabular():
    c = state.BASE
    rows = []
    R.setdefault('r1_params', {})
    for fs, fsname in [('s', 'static'), ('h', 'static+agg12'), ('sK', 'static+lastK'), ('hK', 'static+agg12+lastK')]:
        X = c.FEAT[fs]
        for model in ['xgb', 'rf', 'logistic']:
            for task in ['reg', 'clf']:
                if model == 'logistic' and task == 'reg':
                    continue
                key = f"{model}|{task}|{('static' if fs == 's' else 'hist')}"
                p = P_(key) if fs in ('s', 'h') else tab_tune(c, model, task, X)
                R['r1_params'][f'{model}|{task}|{fs}'] = [str(v) for v in p]
                res = summ([row_from(c, task, tab_fit(c, model, task, X, s, p)[1]) for s in SEEDS])
                rows.append(dict(model=model, task=task, features=fsname, **res))
    tocsv('r1_equal_history_tabular', rows)


@experiment('Neural tuning on the validation partition')
def neural_tuning():
    c = state.BASE
    rows = []
    grid = list(itertools.product([32, 64, 128], [0.1, 0.3], [0.001, 0.003]))
    if QUICK:
        grid = grid[:2]
    R['nn_tuned'] = {}
    for name in ['full', 'mlp_hist']:
        for task in ['reg', 'clf']:
            best = None
            for h_, dr, lr in grid:
                cfg = dict(CFG[name], h=h_, drop=dr, lr=lr)
                pv, _, _m = nn_fitpred(c, cfg, task, 0)
                v = r2_score(c.y_reg[c.va], pv) if task == 'reg' else average_precision_score(c.late[c.va], pv)
                rows.append(dict(model=name, task=task, h=h_, drop=dr, lr=lr, val_score=v))
                if best is None or v > best[0]:
                    best = (v, cfg)
            R['nn_tuned'][f'{name}|{task}'] = {k: best[1][k] for k in ('h', 'drop', 'lr')}
    tocsv('r1_nn_tuning_grid', rows)


@experiment('Neural models with equal history inputs')
def equal_history_neural():
    c = state.BASE
    rows = []
    for name in ['full', 'full_h', 'gru_h', 'mlp', 'mlp_hist', 'mlp_histK']:
        for task in ['reg', 'clf']:
            res = summ([row_from(c, task, fitpred(c, name, task, s)[1]) for s in SEEDS])
            rows.append(dict(model=name, task=task, tuned=False, **res))
    for name in ['full', 'mlp_hist']:
        for task in ['reg', 'clf']:
            tp = R.get('nn_tuned', {}).get(f'{name}|{task}')
            if not tp:
                continue
            cfg = dict(CFG[name], **tp)
            res = summ([row_from(c, task, nn_fitpred(c, cfg, task, s)[1]) for s in SEEDS])
            rows.append(dict(model=name + '_tuned', task=task, tuned=True, **res))
    tocsv('r1_equal_history_neural', rows)


@experiment('Sequence length, temporal encoders, and graph variants')
def sequence_length_and_architectures():
    rows = []
    for Kv in [5, 10] if QUICK else [5, 10, 20, 40]:
        c = build_ctx(K=Kv)
        for task in ['reg', 'clf']:
            res = summ([row_from(c, task, nn_fitpred(c, CFG['full'], task, s)[1]) for s in SEEDS])
            rows.append(dict(K=Kv, model='full (GRU)', task=task, **res))
            for model in ['xgb']:
                p = tuple((None if v == 'None' else int(v) if v.isdigit() else float(v) for v in R['r1_params'].get(f'{model}|{task}|sK', [str(v) for v in P_(f'{model}|{task}|hist')])))
                res = summ([row_from(c, task, tab_fit(c, model, task, c.FEAT['sK'], s, p)[1]) for s in SEEDS])
                rows.append(dict(K=Kv, model='xgb on flattened sequence', task=task, **res))
    tocsv('r1_k_sweep', rows)
    rows = []
    c = state.BASE
    for name in ['full', 'full_lstm', 'full_tcn', 'full_meanpool', 'full_gattr', 'gcn_attr', 'no_graph', 'no_temporal']:
        for task in ['reg', 'clf']:
            res = summ([row_from(c, task, fitpred(c, name, task, s)[1]) for s in SEEDS])
            rows.append(dict(model=name, task=task, **res))
    tocsv('r1_architectures', rows)
