import copy
import json
import os
import platform
import sys
import time
import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
sys.path.insert(0, '.')
import lib
from lib import *
QUICK = os.environ.get('QUICK') == '1'
os.makedirs('results', exist_ok=True)
HW = dict(platform=platform.platform(), python=sys.version.split()[0], cpu_count=os.cpu_count(), torch=torch.__version__, sklearn=sklearn.__version__, xgboost=xgb.__version__, numpy=np.__version__, pandas=pd.__version__)
MAXEP, PAT, BS = (6, 3, 256) if QUICK else (60, 8, 256)


def train_nn(D_, variant, seed, tr, va, te):
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(*VARIANTS[variant], D_.A, D_.o, D_.d)
    opt = torch.optim.Adam(model.parameters(), 0.001)
    m0, s0 = (D_.y_reg[tr].mean(), D_.y_reg[tr].std())
    y = torch.tensor(((D_.y_reg - m0) / s0).astype(np.float32))
    best, bs, bad, ep_ = (1000000000.0, None, 0, 0)
    for ep in range(MAXEP):
        model.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            ((model(*batch(D_, b)) - y[b]) ** 2).mean().backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum((((model(*batch(D_, va[i:i + 2048])) - y[va[i:i + 2048]]) ** 2).sum().item() for i in range(0, len(va), 2048))) / len(va)
        ep_ = ep + 1
        if vl < best - 1e-05:
            best, bs, bad = (vl, copy.deepcopy(model.state_dict()), 0)
        else:
            bad += 1
            if bad >= PAT:
                break
    model.load_state_dict(bs)
    model.eval()
    return (predict(model, D_, va) * s0 + m0, predict(model, D_, te) * s0 + m0, ep_)


def fit_tab(D_, name, seed, tr, va, te):
    X = D_.X
    y = D_.y_reg
    m = {'linear': lambda: LinearRegression(), 'rf': lambda: RandomForestRegressor(200, min_samples_leaf=20, n_jobs=2, random_state=seed), 'xgb': lambda: xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, n_jobs=2, random_state=seed)}[name]().fit(X[tr], y[tr])
    return (m.predict(X[va]), m.predict(X[te]), 0)
REFERENCE = {'linear': (1.0, -137.844, 0.508, 0.514), 'rf': (0.499, 0.475, 0.498, 0.502), 'xgb': (0.545, 0.54, 0.504, 0.505)}
rows = []
for tag, extra in [('all nine', list(EXCL)), ('selected', [])]:
    set_features(extra)
    D_ = Data(438)
    tr, va, te = split_idx(D_, (K - 1, 438), (438, 532), (532, D_.W))
    for nm in ['linear', 'rf', 'xgb']:
        v = []
        t = []
        for s in [0] if nm == 'linear' else range(3):
            pv, pt, _ = fit_tab(D_, nm, s, tr, va, te)
            v.append(r2_score(D_.y_reg[va], pv))
            t.append(r2_score(D_.y_reg[te], pt))
        rows.append(dict(inputs=tag, model=nm, val_r2=np.mean(v), test_r2=np.mean(t)))
rc = pd.DataFrame(rows)
print(rc.round(3).to_string(index=False))
ref = {('all nine', 'linear'): (1.0, -137.844), ('all nine', 'rf'): (0.499, 0.475), ('all nine', 'xgb'): (0.545, 0.54), ('selected', 'linear'): (0.508, 0.514), ('selected', 'rf'): (0.498, 0.502), ('selected', 'xgb'): (0.504, 0.505)}
rc['reference_val'] = [ref[a, b][0] for a, b in zip(rc.inputs, rc.model)]
rc['reference_test'] = [ref[a, b][1] for a, b in zip(rc.inputs, rc.model)]
rc['reproduces'] = [abs(v - pv) < 0.01 and abs(t - pt) <= max(0.01, 0.01 * abs(pt)) for v, t, pv, pt in zip(rc.val_r2, rc.test_r2, rc.reference_val, rc.reference_test)]
print(rc[['inputs', 'model', 'reference_val', 'reference_test', 'reproduces']].to_string(index=False))
rc.to_csv('results/sa0_reproduction_check.csv', index=False)
set_features(list(EXCL))
D_ = Data(438)
W_ = D_.W
tr_w = (D_.sw >= K - 1) & (D_.sw < 438)
va_w = (D_.sw >= 438) & (D_.sw < 532)
te_w = D_.sw >= 532
raw = D_.Dyn_raw
dly = D_.delay
names = list(DYN)
rows = []
Wi, Ri = (D_.sw, D_.sr)
for j, nm in enumerate(names):
    x = raw[Wi, Ri, j]
    xl = raw[np.maximum(Wi - 1, 0), Ri, j]
    y = D_.y_reg
    mu, sd = (raw[:438].reshape(-1, len(names))[:, j].mean(), raw[:438].reshape(-1, len(names))[:, j].std())
    lo, hi = (raw[:438].reshape(-1, len(names))[:, j].min(), raw[:438].reshape(-1, len(names))[:, j].max())
    a, b = np.polyfit(x[tr_w], y[tr_w], 1)
    r2f = lambda m_: 1 - ((y[m_] - (a * x[m_] + b)) ** 2).sum() / ((y[m_] - y[m_].mean()) ** 2).sum()
    rows.append(dict(variable=nm, selected=nm not in EXCL, corr_same_week_train=np.corrcoef(x[tr_w], y[tr_w])[0, 1], corr_same_week_test=np.corrcoef(x[te_w], y[te_w])[0, 1], corr_previous_week_train=np.corrcoef(xl[tr_w], y[tr_w])[0, 1], single_var_R2_val=r2f(va_w), single_var_R2_test=r2f(te_w), test_mean_shift_in_train_sd=(x[te_w].mean() - mu) / sd, test_sd_over_train_sd=x[te_w].std() / sd, share_test_outside_train_range=float(((x[te_w] < lo) | (x[te_w] > hi)).mean())))
dg = pd.DataFrame(rows)
sel = [j for j, n in enumerate(names) if n not in EXCL]
Xs = raw[Wi, Ri][:, sel]
for j, n in enumerate(names):
    if n in EXCL:
        m_ = LinearRegression().fit(Xs[tr_w], raw[Wi, Ri, j][tr_w])
        dg.loc[dg.variable == n, 'R2_from_six_selected_inputs'] = m_.score(Xs[tr_w], raw[Wi, Ri, j][tr_w])
op = pd.read_csv(lib.D + 'weekly_route_operations.csv')
trd = pd.read_csv(lib.D + 'trade_routes.csv')
mm = op.merge(trd[['route_id', 'distance_km']], on='route_id')
Z = np.log(mm[['trade_volume_tonnes', 'distance_km']].values.astype(float))
c_ = np.log(mm['carbon_emissions_tonnes'].values.astype(float))
lm = LinearRegression().fit(Z, c_)
dg.loc[dg.variable == 'carbon_emissions_tonnes', 'R2_log_carbon_on_log_volume_log_distance'] = lm.score(Z, c_)
dg.to_csv('results/sa1_variable_diagnostics.csv', index=False)
print(dg.round(3).to_string(index=False))
F, Cn, Cb = ('freight_cost_usd', 'container_availability_index', 'carbon_emissions_tonnes')
CONFIGS = {'selected (6 inputs)': [], '+ freight cost': [F], '+ container availability': [Cn], '+ carbon emissions': [Cb], '+ freight + container': [F, Cn], '+ freight + carbon': [F, Cb], '+ container + carbon': [Cn, Cb], 'all nine inputs': [F, Cn, Cb]}
NN_CONFIGS = ['selected (6 inputs)', '+ freight cost', '+ container availability', '+ carbon emissions', 'all nine inputs']
SEEDS5 = [0, 1] if QUICK else [0, 1, 2, 3, 4]
OUT = 'results/sa2_inclusion_runs.jsonl'
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        j = json.loads(l)
        done.add((j['config'], j['model'], j['seed']))


def log(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec) + '\n')
t_all = time.time()
for cname, extra in CONFIGS.items():
    set_features(extra)
    D_ = Data(438)
    tr, va, te = split_idx(D_, (K - 1, 438), (438, 532), (532, D_.W))
    yv, yt = (D_.y_reg[va], D_.y_reg[te])
    jobs = [('linear', 0), *[('rf', s) for s in SEEDS5], *[('xgb', s) for s in SEEDS5]]
    if cname in NN_CONFIGS:
        jobs += [(v, s) for v in ['mlp', 'full'] for s in SEEDS5]
    for model, seed in jobs:
        if (cname, model, seed) in done:
            continue
        t0 = time.time()
        pv, pt, ep = (fit_tab if model in ('linear', 'rf', 'xgb') else lambda D__, m, s, a, b, c: train_nn(D__, m, s, a, b, c))(D_, model, seed, tr, va, te)
        rec = dict(config=cname, model=model, seed=seed, n_inputs=len(DYN), val_r2=float(r2_score(yv, pv)), test_r2=float(r2_score(yt, pt)), test_mae=float(mean_absolute_error(yt, pt)), epochs=ep, sec=time.time() - t0)
        log(rec)
        print(f"{cname:26s} {model:7s} s{seed}  val {rec['val_r2']:8.3f}  test {rec['test_r2']:9.3f}  ({rec['sec']:.0f}s, total {(time.time() - t_all) / 60:.1f} min)", flush=True)
print('finished', (time.time() - t_all) / 60, 'min')
runs = pd.DataFrame([json.loads(l) for l in open(OUT)])
runs.to_csv('results/sa2_inclusion_all_runs.csv', index=False)
g = runs.groupby(['config', 'model']).agg(n=('seed', 'count'), val_r2=('val_r2', 'mean'), val_r2_sd=('val_r2', 'std'), test_r2=('test_r2', 'mean'), test_r2_sd=('test_r2', 'std'), test_mae=('test_mae', 'mean')).reset_index()
order = {k: i for i, k in enumerate(CONFIGS)}
g['o'] = g.config.map(order)
g = g.sort_values(['o', 'model']).drop(columns='o')
g.to_csv('results/sa2_inclusion_summary.csv', index=False)
pd.set_option('display.width', 200)
print(g.round(3).to_string(index=False))
json.dump({'hardware': HW, 'quick': QUICK, 'seeds': SEEDS5, 'MAXEP': MAXEP, 'PAT': PAT, 'data_dir': lib.D}, open('results/sa_config.json', 'w'), indent=1)
