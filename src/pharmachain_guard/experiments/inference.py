import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from sklearn.metrics import r2_score

from .. import state
from ..config import CFG, NBOOT, OUT, SEEDS_STAT, STAT_MODELS
from ..evaluation import row_from
from ..metrics import summ
from ..neural import nn_fitpred
from ..state import STORE, experiment, tocsv
from ..tabular import P_, tab_fit


@experiment('Twenty-seed runs of the principal models')
def seed_runs():
    c = state.BASE
    rows = []
    for label, kind, fs in STAT_MODELS:
        for task in ['reg', 'clf']:
            if kind == 'logistic' and task == 'reg':
                continue
            for s in SEEDS_STAT:
                if kind == 'nn':
                    pv, pt, _m = nn_fitpred(c, CFG[label], task, s)
                else:
                    pv, pt, _m = tab_fit(c, kind, task, c.FEAT[fs], s, P_(f"{kind}|{task}|{('hist' if fs == 'h' else 'static')}"))
                STORE[label, task, s] = (pv, pt)
                rows.append(dict(model=label, task=task, seed=s, **row_from(c, task, pt)))
            print(label, task, 'done', flush=True)
    d = tocsv('r4_all_seeds', rows)
    out = []
    for (m, t), g in d.groupby(['model', 'task']):
        cols = ['R2', 'MAE'] if t == 'reg' else ['PRAUC', 'ROCAUC', 'Brier']
        out.append(dict(model=m, task=t, n_seeds=len(g), **summ(g[cols].to_dict('records'))))
    tocsv('r4_seed_statistics', out)


@experiment('Paired bootstrap, Welch tests, Hedges g, and Holm correction')
def bootstrap_holm():
    c = state.BASE
    rng = np.random.default_rng(0)
    te = c.te
    yr = c.y_reg[te]
    yl = c.late[te]
    idxs = [rng.integers(0, len(te), len(te)) for _ in range(NBOOT)]

    def ens(label, task):
        return np.mean([STORE[label, task, s][1] for s in SEEDS_STAT], 0)

    def met(task, y, p):
        return r2_score(y, p) if task == 'reg' else average_precision_score(y, p)
    rows = []
    d = pd.read_csv(f'{OUT}/r4_all_seeds.csv')
    labels = [l for l, _, _ in STAT_MODELS]
    for task, y, mc in [('reg', yr, 'R2'), ('clf', yl, 'PRAUC')]:
        pf = ens('full', task)
        bf = np.array([met(task, y[i], pf[i]) for i in idxs])
        for l in labels:
            if (l, task, SEEDS_STAT[0]) not in STORE:
                continue
            pm = ens(l, task)
            bm = np.array([met(task, y[i], pm[i]) for i in idxs])
            df_ = bm - bf
            a = d[(d.model == 'full') & (d.task == task)][mc].values
            b = d[(d.model == l) & (d.task == task)][mc].values
            if l == 'full':
                tt = np.nan
                pw = np.nan
                g = 0.0
            elif b.std(ddof=1) == 0:
                tt, pw = stats.ttest_1samp(a, b.mean())
                g = (a.mean() - b.mean()) / a.std(ddof=1) if a.std(ddof=1) > 0 else np.nan
            else:
                tt, pw = stats.ttest_ind(a, b, equal_var=False)
                sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
                g = (1 - 3 / (4 * (len(a) + len(b)) - 9)) * (a.mean() - b.mean()) / sp if sp > 0 else np.nan
            rows.append(dict(metric=mc, model=l, ens_metric=met(task, y, pm), boot_lo=np.percentile(bm, 2.5), boot_hi=np.percentile(bm, 97.5), diff_vs_full=met(task, y, pm) - met(task, y, pf), diff_lo=np.percentile(df_, 2.5), diff_hi=np.percentile(df_, 97.5), welch_p=pw, hedges_g_full_minus_model=g))
    d2 = pd.DataFrame(rows)
    ps = d2.welch_p.values
    ok = ~np.isnan(ps)
    o = np.argsort(np.where(ok, ps, 2))
    n = int(ok.sum())
    mx = 0
    adj = np.full(len(ps), np.nan)
    for rank, ix in enumerate(o[:n]):
        mx = max(mx, min(1, (n - rank) * ps[ix]))
        adj[ix] = mx
    d2['holm_p'] = adj
    tocsv('r4_bootstrap_holm', d2.to_dict('records'))
    print(d2.round(4).to_string())
