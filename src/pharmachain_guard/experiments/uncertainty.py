import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from sklearn.metrics import brier_score_loss
from sklearn.metrics import r2_score

from .. import state
from ..config import OUT, SEEDS, SEEDS_STAT
from ..conformal import cqr_interval, interval_sets, prob_sets
from ..metrics import ece, summ
from ..state import STORE, experiment, tocsv


@experiment('Prediction intervals, coverage by group, probabilities, and seed disagreement')
def intervals_and_probabilities():
    c = state.BASE
    yt = c.y_reg[c.te]
    sd = float(yt.std())
    rows6, rows7, rows8, rows9 = ([], [], [], [])
    late_t = c.late[c.te]
    use = SEEDS_STAT[:len(SEEDS)]
    groups = {g: c.df[g].values[c.te] for g in ['vendor', 'mode', 'group']}
    for label in ['full', 'xgb_hist']:
        acc6 = {}
        acc7 = {}
        acc8 = {}
        for s in use:
            pv, pt = STORE[label, 'reg', s]
            iv = interval_sets(c, pv, pt)
            iv['cqr'] = cqr_interval(c, s)
            for k, (lo, hi) in iv.items():
                acc6.setdefault(k, []).append(dict(coverage=float(np.mean((yt >= lo) & (yt <= hi))), width=float(np.mean(hi - lo)), norm_width=float(np.mean(hi - lo) / sd)))
                for g, arr in groups.items():
                    for lev, n_ in pd.Series(arr).value_counts().items():
                        if n_ >= 30:
                            mk_ = arr == lev
                            acc7.setdefault((g, lev, n_, k), []).append(float(np.mean((yt[mk_] >= lo[mk_]) & (yt[mk_] <= hi[mk_]))))
            for k, p in prob_sets(c, pv, pt).items():
                acc8.setdefault(k, []).append(dict(PRAUC=float(average_precision_score(late_t, p)), Brier=float(brier_score_loss(late_t, np.clip(p, 0, 1))), ECE=ece(p, late_t)))
        for k, v in acc6.items():
            rows6.append(dict(model=label, method=k, **summ(v)))
        for (g, lev, n_, k), v in acc7.items():
            rows7.append(dict(model=label, by=g, level=lev, n_test=int(n_), method=k, coverage=float(np.mean(v))))
        for k, v in acc8.items():
            rows8.append(dict(model=label, probability=k, **summ(v)))
    d6 = tocsv('r6_intervals', rows6)
    print(d6[['model', 'method', 'coverage', 'width', 'norm_width']].round(3).to_string())
    d7 = pd.DataFrame(rows7)
    piv = d7.pivot_table(index=['model', 'by', 'level', 'n_test'], columns='method', values='coverage').reset_index()
    piv.to_csv(f'{OUT}/r7_group_coverage.csv', index=False)
    print('[saved r7_group_coverage.csv]', len(piv))
    tocsv('r8_probabilities', rows8)
    for label in ['full', 'xgb_hist']:
        P = np.array([STORE[label, 'reg', s][1] for s in SEEDS_STAT])
        m = P.mean(0)
        sdp = P.std(0, ddof=1)
        res = yt - m
        rho = stats.spearmanr(sdp, np.abs(res))[0]
        rows9.append(dict(model=label, n_seeds=len(SEEDS_STAT), mean_seed_sd_days=float(sdp.mean()), seed_var_over_resid_var=float((sdp ** 2).mean() / res.var()), spearman_seedsd_vs_abs_resid=float(rho), ensemble_R2=float(r2_score(yt, m))))
    tocsv('r_epistemic', rows9)
