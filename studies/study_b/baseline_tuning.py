import os, sys, re, json, time, copy, hashlib, random, warnings, zipfile
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import xgboost as xgb
import torch, torch.nn as nn
from scipy import stats
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, roc_auc_score, average_precision_score, precision_recall_curve, f1_score, precision_score, recall_score, matthews_corrcoef, brier_score_loss, log_loss
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
OUT = 'results_scms'
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
K = 10
WIN = 180
MAXEP = 100
PAT = 10
BS = 128
QUICK = os.environ.get('QUICK') == '1'
if QUICK:
    SEEDS = [0, 1]
    MAXEP = 12
    PAT = 4
R = {'config': {'seeds': SEEDS, 'K': K, 'WIN_days': WIN, 'max_epochs': MAXEP, 'patience': PAT, 'batch': BS, 'quick': QUICK}}


def save():
    json.dump(R, open(f'{OUT}/results_scms.json', 'w'), indent=1, default=float)


def load_csv():
    path = os.environ.get('SCMS_CSV')
    if not path:
        path = 'SCMS_Delivery_History_Dataset.csv'
    for enc in ['utf-8', 'latin-1', 'cp1252']:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError('could not read the csv')
raw = load_csv()
norm_name = lambda c: re.sub('[^a-z0-9]+', '_', str(c).lower()).strip('_')
raw.columns = [norm_name(c) for c in raw.columns]
ALIAS = {'country': ['country'], 'managed_by': ['managed_by'], 'fulfill_via': ['fulfill_via'], 'inco': ['vendor_inco_term', 'inco_term'], 'mode': ['shipment_mode'], 'po_date': ['po_sent_to_vendor_date'], 'pq_date': ['pq_first_sent_to_client_date'], 'sched': ['scheduled_delivery_date'], 'deliv': ['delivered_to_client_date'], 'group': ['product_group'], 'subclass': ['sub_classification'], 'vendor': ['vendor'], 'desc': ['item_description'], 'molecule': ['molecule_test_type'], 'brand': ['brand'], 'dosage': ['dosage'], 'form': ['dosage_form'], 'pack': ['unit_of_measure_per_pack'], 'qty': ['line_item_quantity'], 'value': ['line_item_value'], 'unit_price': ['unit_price'], 'site': ['manufacturing_site'], 'first_line': ['first_line_designation'], 'weight': ['weight_kilograms'], 'freight': ['freight_cost_usd'], 'insurance': ['line_item_insurance_usd']}
REQUIRED = ['country', 'vendor', 'sched', 'deliv', 'group', 'mode', 'qty', 'value']
col = {}
for k, cands in ALIAS.items():
    hit = [c for c in raw.columns if c in cands] or [c for c in raw.columns if any((c.startswith(x) for x in cands))]
    col[k] = hit[0] if hit else None
missing = [k for k in REQUIRED if col[k] is None]
print('column mapping:', {k: v for k, v in col.items()})
if missing:
    raise SystemExit(f'Required columns not found: {missing}. Columns in file: {list(raw.columns)}')
df = pd.DataFrame({k: raw[v] if v else np.nan for k, v in col.items()})


def pdate(s):
    d = pd.to_datetime(s, format='%d-%b-%y', errors='coerce')
    if d.isna().mean() > 0.9:
        d = pd.to_datetime(s, errors='coerce')
    return d
for k in ['po_date', 'pq_date', 'sched', 'deliv']:
    df[k] = pdate(df[k])
for k in ['qty', 'value', 'unit_price', 'pack', 'weight', 'freight', 'insurance']:
    df[k] = pd.to_numeric(df[k], errors='coerce')
for k in ['country', 'managed_by', 'fulfill_via', 'inco', 'mode', 'group', 'subclass', 'vendor', 'desc', 'molecule', 'brand', 'dosage', 'form', 'site', 'first_line']:
    df[k] = df[k].astype(str).str.strip().replace({'nan': 'unknown', 'None': 'unknown', '': 'unknown'})
R['data'] = {'rows_in_file': int(len(df))}
n0 = len(df)
df = df.dropna(subset=['sched', 'deliv']).reset_index(drop=True)
R['data']['rows_with_valid_scheduled_and_delivered_dates'] = int(len(df))
R['data']['rows_dropped_missing_dates'] = int(n0 - len(df))
df['delay'] = (df.deliv - df.sched).dt.days.astype(float)
lead_known = (df.sched - df.po_date).dt.days
med_lead = float(lead_known[lead_known > 0].median()) if (lead_known > 0).any() else 60.0
df['ref'] = df.po_date.where(df.po_date.notna() & (df.po_date < df.sched), df.sched - pd.to_timedelta(med_lead, unit='D'))
R['data']['po_date_available_share'] = float(df.po_date.notna().mean())
R['data']['median_planned_lead_days'] = med_lead
df = df.sort_values('ref').reset_index(drop=True)
t1, t2 = (df.ref.quantile(0.6), df.ref.quantile(0.8))
is_tr = (df.ref < t1) & (df.deliv < t1)
is_va = (df.ref >= t1) & (df.ref < t2) & (df.deliv < t2)
is_te = df.ref >= t2
tr, va, te = [np.where(m)[0] for m in (is_tr, is_va, is_te)]
R['split'] = {'train': int(len(tr)), 'val': int(len(va)), 'test': int(len(te)), 'purged': int(len(df) - len(tr) - len(va) - len(te)), 'val_start': str(t1.date()), 'test_start': str(t2.date()), 'first_ref': str(df.ref.min().date()), 'last_ref': str(df.ref.max().date())}
lo_, hi_ = np.percentile(df.delay[tr], [1, 99])
df['delay_w'] = df.delay.clip(lo_, hi_)
df['late'] = (df.delay > 0).astype(float)
R['targets'] = {'winsor_low': float(lo_), 'winsor_high': float(hi_), 'late_prevalence': {k: float(df.late.iloc[i].mean()) for k, i in [('train', tr), ('val', va), ('test', te)]}, 'delay_mean': {k: float(df.delay.iloc[i].mean()) for k, i in [('train', tr), ('val', va), ('test', te)]}, 'delay_sd': {k: float(df.delay.iloc[i].std()) for k, i in [('train', tr), ('val', va), ('test', te)]}}
print(json.dumps(R['split'], indent=1))
print(json.dumps(R['targets'], indent=1))
p0 = float(df.late.iloc[tr].mean())
m0 = float(df.delay_w.iloc[tr].mean())
s0 = float(df.delay_w.iloc[tr].std())
ref_ns = df.ref.values.astype('datetime64[ns]').astype('int64')
dlv_ns = df.deliv.values.astype('datetime64[ns]').astype('int64')
WIN_NS = int(WIN * 86400000000000.0)
late = df.late.values
dw = df.delay_w.values


def hist_feats(keys, k=5):
    out = np.zeros((len(df), 3), np.float32)
    for g, idx in pd.Series(np.arange(len(df))).groupby(keys).indices.items():
        o = idx[np.argsort(dlv_ns[idx])]
        dd = dlv_ns[o]
        cl = np.concatenate([[0], np.cumsum(late[o])])
        cd = np.concatenate([[0], np.cumsum(dw[o])])
        hi = np.searchsorted(dd, ref_ns[idx], side='left')
        lo = np.searchsorted(dd, ref_ns[idx] - WIN_NS, side='left')
        n = hi - lo
        out[idx, 0] = np.log1p(n)
        out[idx, 1] = (cl[hi] - cl[lo] + k * p0) / (n + k)
        out[idx, 2] = (cd[hi] - cd[lo] + k * m0) / (n + k)
    return out
lane = (df.vendor + '|' + df.country).values
H = np.concatenate([hist_feats(df.vendor.values), hist_feats(df.country.values), hist_feats(df.site.values), hist_feats(lane)], 1)
H_names = [f'{e}_{s}' for e in ['vendor', 'country', 'site', 'lane'] for s in ['log_n', 'late_rate', 'mean_delay']]
lq = np.log1p(df.qty.fillna(df.qty.median()).values)
lq_m, lq_s = (lq[tr].mean(), lq[tr].std() + 1e-09)
SEQ = np.zeros((len(df), K, 5), np.float32)
vend = df.vendor.values
for g, idx in pd.Series(np.arange(len(df))).groupby(vend).indices.items():
    o = idx[np.argsort(dlv_ns[idx])]
    dd = dlv_ns[o]
    hi = np.searchsorted(dd, ref_ns[idx], side='left')
    for i, h in zip(idx, hi):
        sel = o[max(0, h - K):h]
        L = len(sel)
        if L == 0:
            continue
        SEQ[i, K - L:, 0] = late[sel]
        SEQ[i, K - L:, 1] = (dw[sel] - m0) / s0
        SEQ[i, K - L:, 2] = (lq[sel] - lq_m) / lq_s
        SEQ[i, K - L:, 3] = np.clip((ref_ns[i] - dlv_ns[sel]) / 86400000000000.0 / 365, 0, 3) / 3
        SEQ[i, K - L:, 4] = 1
print('history features built:', H.shape, SEQ.shape)


def rare(s, minc=30):
    vc = s.iloc[tr].value_counts()
    keep = set(vc[vc >= minc].index)
    return s.where(s.isin(keep), 'other')
CATS = ['country', 'managed_by', 'fulfill_via', 'inco', 'mode', 'group', 'subclass', 'form', 'first_line', 'vendor', 'site']
cat_df = pd.get_dummies(pd.concat([rare(df[c]).rename(c) for c in CATS], axis=1), dtype=np.float32)
lead = (df.sched - df.ref).dt.days.clip(0, 365).astype(float)
mon = df.sched.dt.month.values
num = pd.DataFrame({'log_qty': lq, 'log_value': np.log1p(df.value.fillna(df.value.median()).clip(lower=0)), 'log_unit_price': np.log1p(df.unit_price.fillna(df.unit_price.median()).clip(lower=0)), 'planned_lead_days': lead, 'month_sin': np.sin(2 * np.pi * mon / 12), 'month_cos': np.cos(2 * np.pi * mon / 12)})
sc = StandardScaler().fit(num.iloc[tr])
numz = np.clip(sc.transform(num), *np.percentile(sc.transform(num.iloc[tr]), [0.5, 99.5], axis=0)).astype(np.float32)
Xs = np.concatenate([numz, cat_df.values], 1).astype(np.float32)
hsc = StandardScaler().fit(H[tr])
Xh = np.concatenate([Xs, hsc.transform(H).astype(np.float32)], 1)
post = pd.DataFrame({'weight_known': df.weight.notna().astype(float), 'freight_known': df.freight.notna().astype(float), 'log_weight': np.log1p(df.weight.fillna(df.weight.iloc[tr].median()).clip(lower=0)), 'log_freight': np.log1p(df.freight.fillna(df.freight.iloc[tr].median()).clip(lower=0)), 'log_insurance': np.log1p(df.insurance.fillna(df.insurance.iloc[tr].median()).clip(lower=0))})
psc = StandardScaler().fit(post.iloc[tr])
Xp = np.concatenate([Xs, psc.transform(post).astype(np.float32)], 1)
R['features'] = {'n_static': int(Xs.shape[1]), 'n_static_plus_history': int(Xh.shape[1]), 'n_static_plus_post_shipment': int(Xp.shape[1]), 'history_features': H_names}
node_types = ['country', 'vendor', 'site']
cats = {t: sorted(df[t].iloc[tr].unique()) for t in node_types}
offs = {}
n = 0
for t in node_types:
    offs[t] = n
    n += len(cats[t]) + 1
NN_ = n
idmap = {t: {c: i for i, c in enumerate(cats[t])} for t in node_types}
NID = np.stack([[offs[t] + idmap[t].get(c, len(cats[t])) for c in df[t].values] for t in node_types], 1).astype(np.int64)
A = np.zeros((NN_, NN_), np.float32)
for i in tr:
    c, v, s_ = NID[i]
    for a, b in ((c, v), (c, s_), (v, s_)):
        A[a, b] += 1
        A[b, a] += 1
A += np.eye(NN_, dtype=np.float32)
A = A / A.sum(1, keepdims=True)
R['graph'] = {'nodes': int(NN_), 'edges': int(((A > 0).sum() - NN_) // 2), 'countries': len(cats['country']), 'vendors': len(cats['vendor']), 'sites': len(cats['site'])}
print(R['features'], R['graph'])
save()
audit = {}
audit['late_defined_by'] = 'delay = delivered date - scheduled date; late = delay > 0 (delivered and scheduled dates are NOT model inputs)'
audit['post_shipment_fields_excluded'] = ['delivered_to_client_date', 'delivery_recorded_date', 'weight', 'freight_cost', 'line_item_insurance']
audit['corr_log_freight_vs_delay'] = float(np.corrcoef(post.log_freight.iloc[tr], df.delay_w.iloc[tr])[0, 1])
audit['corr_log_weight_vs_delay'] = float(np.corrcoef(post.log_weight.iloc[tr], df.delay_w.iloc[tr])[0, 1])
audit['share_weight_missing'] = float(df.weight.isna().mean())
audit['share_freight_missing'] = float(df.freight.isna().mean())
R['audit'] = audit
print(json.dumps(audit, indent=1))


def reg_m(y, p):
    return dict(MAE=float(mean_absolute_error(y, p)), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=float(r2_score(y, p)))


def best_thr(y, s):
    if len(np.unique(y)) < 2 or np.ptp(s) == 0:
        return 0.5
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-09)
    return float(t[np.argmax(f[:-1])])


def clf_m(y, s, thr):
    yh = (s >= thr).astype(int)
    ok = len(np.unique(y)) > 1
    return dict(PRAUC=float(average_precision_score(y, s)) if ok else float('nan'), ROCAUC=float(roc_auc_score(y, s)) if ok else float('nan'), F1=float(f1_score(y, yh)), Precision=float(precision_score(y, yh, zero_division=0)), Recall=float(recall_score(y, yh)), MCC=float(matthews_corrcoef(y, yh)), Brier=float(brier_score_loss(y, np.clip(s, 0, 1))))


class Net(nn.Module):

    def __init__(s, g, t, raw, n_raw, emb=16, h=64, drop=0.3):
        super().__init__()
        s.g, s.t, s.raw = (g, t, raw)
        s.register_buffer('A', torch.tensor(A))
        if g:
            s.E = nn.Embedding(NN_, emb)
            s.g1 = nn.Linear(2 * emb, h)
            s.g2 = nn.Linear(2 * h, h)
        if t:
            s.gru = nn.GRU(5, h, batch_first=True)
        din = (3 * h if g else 0) + (h if t else 0) + (n_raw if raw else 0)
        s.head = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(s, xr, seq, nid):
        parts = []
        if s.g:
            E = s.E.weight
            Hh = torch.relu(s.g1(torch.cat([E, s.A @ E], 1)))
            Hh = torch.relu(s.g2(torch.cat([Hh, s.A @ Hh], 1)))
            parts.append(Hh[nid].reshape(len(nid), -1))
        if s.t:
            parts.append(s.gru(seq)[1][-1])
        if s.raw:
            parts.append(xr)
        return s.head(torch.cat(parts, -1)).squeeze(-1)
VAR = {'full': (1, 1, 1, 's'), 'no_graph': (0, 1, 1, 's'), 'no_temporal': (1, 0, 1, 's'), 'no_fusion': (1, 1, 0, 's'), 'mlp': (0, 0, 1, 's'), 'mlp_hist': (0, 0, 1, 'h')}
FEATS = {'s': Xs, 'h': Xh, 'p': Xp}


def tens(X, idx):
    return (torch.tensor(X[idx]), torch.tensor(SEQ[idx]), torch.tensor(NID[idx]))


def predict(model, X, idx):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            out.append(model(*tens(X, idx[i:i + 2048])).numpy())
    return np.concatenate(out)


def train_nn(variant, task, seed, fs=None):
    g, t, raw, f = VAR[variant]
    X = FEATS[fs or f]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(g, t, raw, X.shape[1])
    opt = torch.optim.Adam(model.parameters(), 0.001)
    if task == 'reg':
        y = ((df.delay_w.values - m0) / s0).astype(np.float32)
        lf = lambda o, t_: ((o - t_) ** 2).mean()
    else:
        y = df.late.values.astype(np.float32)
        pw = torch.tensor((1 - p0) / p0, dtype=torch.float32)
        lf = lambda o, t_: nn.functional.binary_cross_entropy_with_logits(o, t_, pos_weight=pw)
    yt = torch.tensor(y)
    best, bs, bad, hist = (1000000000.0, None, 0, [])
    for ep in range(MAXEP):
        model.train()
        perm = rng.permutation(tr)
        tl = 0
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            l = lf(model(*tens(X, b)), yt[b])
            l.backward()
            opt.step()
            tl += l.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = float(lf(model(*tens(X, va)), yt[va]).item())
        hist.append((tl / len(tr), vl))
        if vl < best - 1e-05:
            best, bs, bad = (vl, copy.deepcopy(model.state_dict()), 0)
        else:
            bad += 1
            if bad >= PAT:
                break
    model.load_state_dict(bs)
    model.eval()
    return (model, X, hist)
import platform, subprocess


def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ''
hw = {'cpu_model': sh("lscpu | grep 'Model name' | head -1 | cut -d: -f2").strip(), 'cpu_count': os.cpu_count(), 'cpu_mhz': sh("lscpu | grep -i 'CPU MHz' | head -1 | cut -d: -f2").strip(), 'ram_total': sh("free -h | awk '/Mem:/ {print $2}'"), 'gpu_used': 'none (code runs on CPU)', 'python': platform.python_version(), 'torch': torch.__version__, 'xgboost': xgb.__version__, 'sklearn': __import__('sklearn').__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
R['hardware'] = hw
print(json.dumps(hw, indent=1))
save()
import itertools
GR = {'xgb': list(itertools.product([150, 300, 600], [3, 4, 6, 8], [0.03, 0.1])), 'rf': list(itertools.product([200, 400], [8, 16, None], [2, 5, 20])), 'logistic': [(c,) for c in (0.01, 0.1, 1, 10)]}
if QUICK:
    GR = {'xgb': GR['xgb'][:3], 'rf': GR['rf'][:2], 'logistic': GR['logistic'][:2]}
DEFAULT = {'xgb': (300, 4, 0.05), 'rf': (300, None, 5), 'logistic': (0.5,)}
pw_ = (1 - p0) / p0


def mk(model, task, p, seed):
    if model == 'xgb':
        kw = dict(n_estimators=p[0], max_depth=p[1], learning_rate=p[2], subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed)
        return xgb.XGBRegressor(**kw) if task == 'reg' else xgb.XGBClassifier(scale_pos_weight=pw_, **kw)
    if model == 'rf':
        kw = dict(n_estimators=60 if QUICK else p[0], max_depth=p[1], min_samples_leaf=p[2], n_jobs=-1, random_state=seed)
        return RandomForestRegressor(**kw) if task == 'reg' else RandomForestClassifier(class_weight='balanced_subsample', **kw)
    return LogisticRegression(class_weight='balanced', max_iter=3000, C=p[0])


def sc(task, m, X, idx):
    return m.predict(X[idx]) if task == 'reg' else m.predict_proba(X[idx])[:, 1]


def val_metric(task, m, X):
    return r2_score(df.delay_w.values[va], sc('reg', m, X, va)) if task == 'reg' else average_precision_score(df.late.values[va], sc('clf', m, X, va))


def test_rows(model, task, p, X, seeds):
    y = df.delay_w.values if task == 'reg' else df.late.values
    rows = []
    for seed in seeds:
        m = mk(model, task, p, seed).fit(X[tr], y[tr])
        s = sc(task, m, X, te)
        rows.append(reg_m(y[te], s) if task == 'reg' else clf_m(y[te], s, best_thr(y[va], sc('clf', m, X, va))))
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0] for k in rows[0]}
TUNE = {'grid_size': {k: len(v) for k, v in GR.items()}, 'chosen': {}, 'tuned_test': {}, 'default_test': {}}
t0 = time.time()
for fsname, X in [('static', Xs), ('hist', Xh)]:
    for model in ['xgb', 'rf', 'logistic']:
        for task in ['reg', 'clf']:
            if model == 'logistic' and task == 'reg':
                continue
            y = df.delay_w.values if task == 'reg' else df.late.values
            res = []
            for p in GR[model]:
                m = mk(model, task, p, 0).fit(X[tr], y[tr])
                res.append((float(val_metric(task, m, X)), p))
            best = max(res, key=lambda r: r[0])
            key = f'{model}|{task}|{fsname}'
            TUNE['chosen'][key] = {'val_score': best[0], 'params': [v if v is not None else 'None' for v in best[1]]}
            TUNE['tuned_test'][key] = test_rows(model, task, best[1], X, SEEDS)
            TUNE['default_test'][key] = test_rows(model, task, DEFAULT[model], X, SEEDS)
            print(key, 'chosen', best[1], 'val', round(best[0], 4), '| test tuned', {k: round(v[0], 3) for k, v in TUNE['tuned_test'][key].items() if k in ('R2', 'PRAUC')}, 'default', {k: round(v[0], 3) for k, v in TUNE['default_test'][key].items() if k in ('R2', 'PRAUC')}, round(time.time() - t0), 's', flush=True)
R['baseline_tuning'] = TUNE
save()
rows = [dict(setting=k, **{f'tuned_{m}': v[0] for m, v in TUNE['tuned_test'][k].items()}, **{f'default_{m}': v[0] for m, v in TUNE['default_test'][k].items()}) for k in TUNE['tuned_test']]
pd.DataFrame(rows).to_csv(f'{OUT}/baseline_tuning_summary.csv', index=False)
print(pd.DataFrame(rows)[['setting'] + [c for c in pd.DataFrame(rows).columns if c.endswith(('R2', 'PRAUC'))]].round(3).to_string())
zp = 'results_scms_tuning.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(OUT):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), OUT))
print('Saved', zp)
