from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.metrics import r2_score
import xgboost as xgb

from .config import GRID, QUICK, TUNED


def P_(key):
    p = TUNED[key]['params']
    return tuple((None if v == 'None' else v for v in p))


def mk(model, task, p, seed, p0):
    if model == 'xgb':
        kw = dict(n_estimators=p[0], max_depth=p[1], learning_rate=p[2], subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed)
        return xgb.XGBRegressor(**kw) if task == 'reg' else xgb.XGBClassifier(scale_pos_weight=(1 - p0) / p0, **kw)
    if model == 'rf':
        kw = dict(n_estimators=60 if QUICK else p[0], max_depth=p[1], min_samples_leaf=p[2], n_jobs=-1, random_state=seed)
        return RandomForestRegressor(**kw) if task == 'reg' else RandomForestClassifier(class_weight='balanced_subsample', **kw)
    return LogisticRegression(class_weight='balanced', max_iter=3000, C=p[0])


def scr(task, m, X, idx):
    return m.predict(X[idx]) if task == 'reg' else m.predict_proba(X[idx])[:, 1]


def ycol(c, target):
    return {'delay_w': c.df.delay_w.values, 'delay': c.df.delay.values, 'tard': c.df.tard.values, 'late': c.late}[target]


def tab_fit(c, model, task, X, seed, params, target=None, tr_idx=None):
    y = ycol(c, 'late' if task == 'clf' else target or 'delay_w')
    ti = c.tr if tr_idx is None else tr_idx
    m = mk(model, task, params, seed, c.p0).fit(X[ti], y[ti])
    return (scr(task, m, X, c.va), scr(task, m, X, c.te), m)


def tab_tune(c, model, task, X):
    best = None
    for p in GRID[model]:
        v, _, _ = tab_fit(c, model, task, X, 0, p)
        s = r2_score(c.y_reg[c.va], v) if task == 'reg' else average_precision_score(c.late[c.va], v)
        if best is None or s > best[0]:
            best = (s, p)
    return best[1]
