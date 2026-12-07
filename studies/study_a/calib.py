import sys
sys.path.insert(0, '.')
from lib import *
import copy, xgboost as xgb
from sklearn.linear_model import LinearRegression, LogisticRegression
D_ = Data(438)
tr, va, te = split_idx(D_, (K - 1, 438), (438, 532), (532, D_.W))
MAXEP, PAT, BS = (60, 8, 256)


def train_nn(task, seed, variant='full'):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(*VARIANTS[variant], D_.A, D_.o, D_.d)
    opt = torch.optim.Adam(model.parameters(), 0.001)
    if task == 'reg':
        m, s = (D_.y_reg[tr].mean(), D_.y_reg[tr].std())
        y = ((D_.y_reg - m) / s).astype(np.float32)
        lf = lambda o, t: ((o - t) ** 2).mean()
    else:
        m, s = (0, 1)
        y = D_.y_clf
        pw = torch.tensor((1 - y[tr].mean()) / y[tr].mean())
        lf = lambda o, t: nn.functional.binary_cross_entropy_with_logits(o, t, pos_weight=pw)
    yt = torch.tensor(y)
    best, bs, bad = (1000000000.0, None, 0)
    for ep in range(MAXEP):
        model.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            lf(model(*batch(D_, b)), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum((lf(model(*batch(D_, va[i:i + 2048])), yt[va[i:i + 2048]]).item() * len(va[i:i + 2048]) for i in range(0, len(va), 2048))) / len(va)
        if vl < best - 1e-05:
            best, bs, bad = (vl, copy.deepcopy(model.state_dict()), 0)
        else:
            bad += 1
            if bad >= PAT:
                break
    model.load_state_dict(bs)
    return (model, m, s)
out = {}
Xtr = D_.X
lr = LinearRegression().fit(Xtr[tr], D_.y_reg[tr])
out['linear_reg_va'] = lr.predict(Xtr[va])
out['linear_reg_te'] = lr.predict(Xtr[te])
xg = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, n_jobs=1, random_state=0).fit(Xtr[tr], D_.y_reg[tr])
out['xgb_reg_va'] = xg.predict(Xtr[va])
out['xgb_reg_te'] = xg.predict(Xtr[te])
lg = LogisticRegression(class_weight='balanced', max_iter=2000).fit(Xtr[tr], D_.y_clf[tr])
out['linear_clf_va'] = lg.decision_function(Xtr[va])
out['linear_clf_te'] = lg.decision_function(Xtr[te])
xc = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, n_jobs=1, random_state=0, scale_pos_weight=(1 - D_.y_clf[tr].mean()) / D_.y_clf[tr].mean()).fit(Xtr[tr], D_.y_clf[tr])
out['xgb_clf_va'] = xc.predict_proba(Xtr[va])[:, 1]
out['xgb_clf_te'] = xc.predict_proba(Xtr[te])[:, 1]
for seed in range(5):
    mdl, m, s = train_nn('reg', seed)
    out[f'full_reg{seed}_va'] = predict(mdl, D_, va) * s + m
    out[f'full_reg{seed}_te'] = predict(mdl, D_, te) * s + m
    mdl, m, s = train_nn('clf', seed)
    out[f'full_clf{seed}_va'] = predict(mdl, D_, va)
    out[f'full_clf{seed}_te'] = predict(mdl, D_, te)
    print('seed', seed, flush=True)
out['y_reg_va'] = D_.y_reg[va]
out['y_reg_te'] = D_.y_reg[te]
out['y_clf_va'] = D_.y_clf[va]
out['y_clf_te'] = D_.y_clf[te]
out['w_va'] = D_.sw[va]
out['w_te'] = D_.sw[te]
np.savez('results/calib_preds.npz', **out)
print('saved')
