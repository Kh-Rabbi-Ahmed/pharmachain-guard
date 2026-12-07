import json
import os

import numpy as np
import torch

from .. import state
from ..audit import Scorer, calib_state, commit, run_audit
from ..config import CFG, OUT
from ..neural import nn_fitpred
from ..state import experiment, tocsv
from ..tabular import P_, tab_fit


@experiment('Replay audit, tamper study, timing, and numerical reproducibility')
def replay_tamper_and_timing():
    c = state.BASE
    rows = []
    timing = []
    plat = []
    pv_f, pt_f, m_f = nn_fitpred(c, CFG['full'], 'reg', 0)
    sc_f = Scorer(c, 'nn', m_f)
    run_audit(c, 'PharmaChain-Guard (full)', sc_f, pv_f, rows, timing)
    pv_x, pt_x, m_x = tab_fit(c, 'xgb', 'reg', c.FEAT['h'], 0, P_('xgb|reg|hist'))
    sc_x = Scorer(c, 'xgb', m_x, 'h')
    run_audit(c, 'XGBoost + history', sc_x, pv_x, rows, timing)
    tocsv('r9_replay_tamper', rows)
    tocsv('r9_replay_timing', timing)
    base = sc_f.predict(c.te, 'float32', threads=4)
    for tag, kw in [('float32, 1 thread', dict(dtype='float32', threads=1)), ('float64, 4 threads', dict(dtype='float64', threads=4)), ('float64, 1 thread', dict(dtype='float64', threads=1))]:
        p = sc_f.predict(c.te, **kw)
        plat.append(dict(model='full', comparison=f'float32, 4 threads vs {tag}', max_abs_diff_days=float(np.max(np.abs(p - base))), tolerance_days=0.001, within_tolerance=bool(np.max(np.abs(p - base)) <= 0.001)))
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    px1 = m_x.predict(c.FEAT['h'][c.te])
    m_x.set_params(n_jobs=1)
    px2 = m_x.predict(c.FEAT['h'][c.te])
    m_x.set_params(n_jobs=-1)
    plat.append(dict(model='xgb_hist', comparison='n_jobs=-1 vs n_jobs=1', max_abs_diff_days=float(np.max(np.abs(px1 - px2))), tolerance_days=0.001, within_tolerance=bool(np.max(np.abs(px1 - px2)) <= 0.001)))
    tocsv('r9_replay_numeric_repro', plat)
    os.makedirs(f'{OUT}/replay_artifacts', exist_ok=True)
    k = calib_state(c, pv_f)
    recs, head = commit(c, sc_f, c.te, k)
    json.dump(dict(env=state.HW, head=head, kappa=k, records=recs, pred_exact=[float(x) for x in sc_f.predict(c.te)]), open(f'{OUT}/replay_artifacts/record_full_seed0.json', 'w'))
    torch.save(m_f.state_dict(), f'{OUT}/replay_artifacts/full_seed0.pt')
    json.dump(dict(mu=m_f.mu, sd=m_f.sd), open(f'{OUT}/replay_artifacts/full_seed0_norm.json', 'w'))
    print('artefacts saved')
