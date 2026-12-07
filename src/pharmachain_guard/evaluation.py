import hashlib

import numpy as np

from .config import CFG
from .metrics import clf_m, reg_m, summ
from .neural import nn_fitpred
from .tabular import tab_fit, ycol


def model_digest(m):
    h = hashlib.sha256()
    if hasattr(m, 'state_dict'):
        for k, v in sorted(m.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().astype(np.float32).tobytes())
    elif hasattr(m, 'get_booster'):
        h.update(bytes(m.get_booster().save_raw()))
    else:
        h.update(str(m.stub_digest()).encode())
    return h.hexdigest()


def fitpred(c, name, task, seed, **kw):
    if name in ('xgb', 'rf', 'logistic'):
        return tab_fit(c, name, task, kw['X'], seed, kw['params'], kw.get('target'), kw.get('tr_idx'))
    return nn_fitpred(c, CFG[name] if isinstance(name, str) else name, task, seed, kw.get('target'), kw.get('tr_idx'))


def row_from(c, task, pt, target='delay_w'):
    return reg_m(ycol(c, target)[c.te], pt) if task == 'reg' else clf_m(c.late[c.te], pt)


def eval_cfg(c, name, seeds, **kw):
    out = {}
    for task in ['reg', 'clf']:
        rows = [row_from(c, task, fitpred(c, name, task, s, **kw)[1]) for s in seeds]
        out[task] = summ(rows)
    return out
