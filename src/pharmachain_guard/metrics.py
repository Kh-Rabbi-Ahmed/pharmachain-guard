import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score
from sklearn.metrics import brier_score_loss
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import roc_auc_score


def reg_m(y, p):
    return dict(MAE=float(mean_absolute_error(y, p)), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=float(r2_score(y, p)))


def clf_m(y, s):
    ok = len(np.unique(y)) > 1
    return dict(PRAUC=float(average_precision_score(y, s)) if ok else float('nan'), ROCAUC=float(roc_auc_score(y, s)) if ok else float('nan'), Brier=float(brier_score_loss(y, np.clip(s, 0, 1))))


def ece(p, y, bins=10):
    o = np.argsort(p)
    return float(sum((len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in np.array_split(o, bins))))


def summ(rows, keys=None):
    keys = keys or rows[0].keys()
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = float(v.mean())
        out[k + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out[k + '_ci_lo'], out[k + '_ci_hi'] = (out[k] - stats.t.ppf(0.975, len(v) - 1) * out[k + '_sd'] / np.sqrt(len(v)), out[k] + stats.t.ppf(0.975, len(v) - 1) * out[k + '_sd'] / np.sqrt(len(v))) if len(v) > 1 else (np.nan, np.nan)
    return out
