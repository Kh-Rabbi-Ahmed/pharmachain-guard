import sys
sys.path.insert(0, '.')
from lib import *
import copy, pickle
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.dummy import DummyRegressor, DummyClassifier
import xgboost as xgb
mode = sys.argv[1]
FS = os.environ.get('FEATSET', 'pre')
OUT = f'results/sk_{mode}_{FS}.jsonl'
if mode == 'main':
    TR, VA, TE, TE0 = ((K - 1, 438), (438, 532), (532, 626), 532)
    TRAIN_END = 438
else:
    TR, VA, TE, TE0 = ((K - 1, 250), (250, 340), (532, 626), 532)
    TRAIN_END = 250
D = Data(TRAIN_END)
tr, va, te = split_idx(D, TR, VA, TE)


def make(name, task, seed):
    if task == 'reg':
        return {'mean': DummyRegressor(), 'linear': LinearRegression(), 'rf': RandomForestRegressor(200, min_samples_leaf=20, n_jobs=1, random_state=seed), 'xgb': xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, n_jobs=1, random_state=seed)}[name]
    pw = (1 - D.y_clf[tr].mean()) / D.y_clf[tr].mean()
    return {'mean': DummyClassifier(strategy='prior'), 'linear': LogisticRegression(class_weight='balanced', max_iter=2000), 'rf': RandomForestClassifier(200, min_samples_leaf=20, n_jobs=1, random_state=seed, class_weight='balanced_subsample'), 'xgb': xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, n_jobs=1, random_state=seed, scale_pos_weight=pw)}[name]


def score(model, task, X):
    return model.predict(X) if task == 'reg' else model.predict_proba(X)[:, 1]
for task in ['reg', 'clf']:
    for name in ['mean', 'linear', 'rf', 'xgb']:
        for seed in [0] if name in ('mean', 'linear') else [0, 1, 2, 3, 4]:
            y = D.y_reg if task == 'reg' else D.y_clf
            model = make(name, task, seed)
            t0 = time.time()
            model.fit(D.X[tr], y[tr])
            ttrain = time.time() - t0
            rec = dict(task=task, variant=name, seed=seed, mode=mode, train_sec=ttrain)
            thr = None
            if task == 'clf':
                sv = score(model, task, D.X[va])
                thr = best_thr(D.y_clf[va], sv) if np.ptp(sv) > 0 else 0.5
                rec['thr'] = thr
            ev = lambda Dd: reg_metrics(y[te], score(model, task, Dd.X[te])) if task == 'reg' else clf_metrics(y[te], score(model, task, Dd.X[te]), thr)
            rec['test'] = ev(D)
            if mode == 'main' and FS != 'all9':
                t1 = time.time()
                score(model, task, D.X[te[:2048]])
                rec['infer_ms'] = (time.time() - t1) / 2048 * 1000
                rec['size_mb'] = len(pickle.dumps(model)) / 1000000.0
                rob = {}
                for kind, lv in [('noise', 0.25), ('noise', 0.5), ('missing', 0.15), ('missing', 0.3)]:
                    acc = []
                    for rep in range(3):
                        Dp = copy.copy(D)
                        Dp.build(D.perturbed(kind, lv, 100 + rep, TE0))
                        acc.append(ev(Dp))
                    rob[f'{kind}{lv}'] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
                rec['robust'] = rob
            with open(OUT, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(mode, FS, task, name, seed, {k: round(v, 3) for k, v in rec['test'].items()}, flush=True)
