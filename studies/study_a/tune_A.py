import sys, itertools, json, time
sys.path.insert(0, '.')
from lib import *
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
D_ = Data(438)
tr, va, te = split_idx(D_, (K - 1, 438), (438, 532), (532, D_.W))
X = D_.X
pw = (1 - D_.y_clf[tr].mean()) / D_.y_clf[tr].mean()
import os
out = json.load(open('results/tuned_A.json')) if os.path.exists('results/tuned_A.json') else {'grid': {}, 'chosen': {}, 'test': {}}


def score(task, m, idx):
    return m.predict(X[idx]) if task == 'reg' else m.predict_proba(X[idx])[:, 1]


def vscore(task, m):
    return r2_score(D_.y_reg[va], score('reg', m, va)) if task == 'reg' else average_precision_score(D_.y_clf[va], score('clf', m, va))


def make(model, task, p, seed):
    if model == 'xgb':
        kw = dict(n_estimators=p[0], max_depth=p[1], learning_rate=p[2], subsample=0.8, n_jobs=1, random_state=seed)
        return xgb.XGBRegressor(**kw) if task == 'reg' else xgb.XGBClassifier(scale_pos_weight=pw, **kw)
    if model == 'rf':
        kw = dict(n_estimators=p[0], max_depth=p[1], min_samples_leaf=p[2], n_jobs=1, random_state=seed)
        return RandomForestRegressor(**kw) if task == 'reg' else RandomForestClassifier(class_weight='balanced_subsample', **kw)
    return LogisticRegression(class_weight='balanced', max_iter=3000, C=p[0])
GR = {'xgb': list(itertools.product([150, 300, 600], [2, 3, 4, 6], [0.03, 0.1])), 'rf': list(itertools.product([100, 300], [8, None], [5, 20, 50])), 'logistic': [(c,) for c in (0.01, 0.1, 1, 10)]}
t0 = time.time()
for model in ['xgb', 'rf', 'logistic']:
    for task in ['reg', 'clf']:
        if model == 'logistic' and task == 'reg':
            continue
        if f'{model}|{task}' in out['test']:
            continue
        y = D_.y_reg if task == 'reg' else D_.y_clf
        res = []
        for p in GR[model]:
            m = make(model, task, p, 0).fit(X[tr], y[tr])
            res.append((vscore(task, m), p))
        best = max(res, key=lambda r: r[0])
        out['grid'][f'{model}|{task}'] = [(float(s), list(map(lambda v: v if v is not None else 'None', p))) for s, p in res]
        out['chosen'][f'{model}|{task}'] = [float(best[0]), [v if v is not None else 'None' for v in best[1]]]
        rows = []
        for seed in range(5):
            m = make(model, task, best[1], seed).fit(X[tr], y[tr])
            s = score(task, m, te)
            if task == 'reg':
                rows.append(reg_metrics(D_.y_reg[te], s))
            else:
                thr = best_thr(D_.y_clf[va], score('clf', m, va))
                rows.append(clf_metrics(D_.y_clf[te], s, thr))
        out['test'][f'{model}|{task}'] = {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1))] for k in rows[0]}
        print(model, task, 'best val', round(best[0], 4), best[1], {k: round(v[0], 3) for k, v in out['test'][f'{model}|{task}'].items()}, round(time.time() - t0), 's', flush=True)
        json.dump(out, open('results/tuned_A.json', 'w'), indent=1)
print('DONE')
