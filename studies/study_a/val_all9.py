import sys, os, json, copy
sys.path.insert(0, '.')
from lib import *
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
FS = os.environ.get('FEATSET', 'pre')
D_ = Data(438)
tr, va, te = split_idx(D_, (K - 1, 438), (438, 532), (532, D_.W))
X = D_.X
out = {}


def r2(i, p):
    return float(r2_score(D_.y_reg[i], p))
for nm, mk in [('linear', lambda s: LinearRegression()), ('rf', lambda s: RandomForestRegressor(200, min_samples_leaf=20, n_jobs=1, random_state=s)), ('xgb', lambda s: xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, n_jobs=1, random_state=s))]:
    v = []
    t = []
    for s in [0] if nm == 'linear' else range(3):
        m = mk(s).fit(X[tr], D_.y_reg[tr])
        v.append(r2(va, m.predict(X[va])))
        t.append(r2(te, m.predict(X[te])))
    out[nm] = {'val_r2': float(np.mean(v)), 'test_r2': float(np.mean(t))}
for variant in ['mlp', 'full']:
    v = []
    t = []
    for seed in range(3):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Net(*VARIANTS[variant], D_.A, D_.o, D_.d)
        opt = torch.optim.Adam(model.parameters(), 0.001)
        m0, s0 = (D_.y_reg[tr].mean(), D_.y_reg[tr].std())
        y = torch.tensor(((D_.y_reg - m0) / s0).astype(np.float32))
        best, bs, bad = (1000000000.0, None, 0)
        for ep in range(60):
            model.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                ((model(*batch(D_, b)) - y[b]) ** 2).mean().backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = sum((((model(*batch(D_, va[i:i + 2048])) - y[va[i:i + 2048]]) ** 2).sum().item() for i in range(0, len(va), 2048))) / len(va)
            if vl < best - 1e-05:
                best, bs, bad = (vl, copy.deepcopy(model.state_dict()), 0)
            else:
                bad += 1
                if bad >= 8:
                    break
        model.load_state_dict(bs)
        model.eval()
        v.append(r2(va, predict(model, D_, va) * s0 + m0))
        t.append(r2(te, predict(model, D_, te) * s0 + m0))
    out[variant] = {'val_r2': float(np.mean(v)), 'test_r2': float(np.mean(t))}
    print(FS, variant, out[variant], flush=True)
json.dump(out, open(f'results/val_all9_{FS}.json', 'w'), indent=1)
print(FS, json.dumps(out))
