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


def fit_sk(name, task, seed, X):
    if task == 'reg':
        m = {'mean': None, 'linear': LinearRegression(), 'rf': RandomForestRegressor(60 if QUICK else 300, min_samples_leaf=5, n_jobs=-1, random_state=seed), 'xgb': xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed)}[name]
        y = df.delay_w.values
    else:
        y = df.late.values
        pw = (1 - p0) / p0
        m = {'mean': None, 'linear': LogisticRegression(class_weight='balanced', max_iter=3000, C=0.5), 'rf': RandomForestClassifier(60 if QUICK else 300, min_samples_leaf=5, n_jobs=-1, random_state=seed, class_weight='balanced_subsample'), 'xgb': xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed, scale_pos_weight=pw)}[name]
    if m is None:
        return (None, y)
    m.fit(X[tr], y[tr])
    return (m, y)


def sk_scores(m, task, X, idx):
    if m is None:
        return np.full(len(idx), df.delay_w.iloc[tr].mean() if task == 'reg' else p0)
    return m.predict(X[idx]) if task == 'reg' else m.predict_proba(X[idx])[:, 1]
RES = []
PRED = {}


def record(name, task, seed, sv, st, extra=None):
    yv = df.delay_w.values[va] if task == 'reg' else df.late.values[va]
    yt_ = df.delay_w.values[te] if task == 'reg' else df.late.values[te]
    if task == 'reg':
        r = reg_m(yt_, st)
    else:
        thr = best_thr(yv, sv)
        r = clf_m(yt_, st, thr)
        r['thr'] = thr
    r.update(model=name, task=task, seed=seed)
    RES.append(r)
    PRED[name, task, seed] = (sv, st)
t0 = time.time()
for task in ['reg', 'clf']:
    for base in ['mean', 'linear', 'rf', 'xgb']:
        for fsname, X in [('static', Xs), ('hist', Xh)]:
            if base == 'mean' and fsname == 'hist':
                continue
            nm = base if fsname == 'static' else base + '_hist'
            for seed in [0] if base in ('mean', 'linear') else SEEDS:
                m, _ = fit_sk(base, task, seed, X)
                record(nm, task, seed, sk_scores(m, task, X, va), sk_scores(m, task, X, te))
    for v in VAR:
        for seed in SEEDS:
            model, X, hist = train_nn(v, task, seed)
            sv, st = (predict(model, X, va), predict(model, X, te))
            if task == 'reg':
                sv, st = (sv * s0 + m0, st * s0 + m0)
            else:
                sv, st = (1 / (1 + np.exp(-sv)), 1 / (1 + np.exp(-st)))
            record(v, task, seed, sv, st)
            if v == 'full' and seed == 0:
                R.setdefault('loss_curve_full_' + task, hist)
    print(task, 'done', round(time.time() - t0), 's')
res = pd.DataFrame(RES)
res.to_csv(f'{OUT}/all_runs.csv', index=False)


def summarize(task, cols):
    d = res[res.task == task].groupby('model')[cols].agg(['mean', 'std'])
    d.columns = [f'{a}_{b}' for a, b in d.columns]
    return d
summ = {t: summarize(t, c) for t, c in [('reg', ['MAE', 'RMSE', 'R2']), ('clf', ['PRAUC', 'ROCAUC', 'F1', 'Precision', 'Recall', 'MCC', 'Brier'])]}
for t, d in summ.items():
    print('\n', t)
    print(d.round(3).to_string())
    d.to_csv(f'{OUT}/summary_{t}.csv')
R['main_results'] = {t: {m: {k: float(v) for k, v in row.items()} for m, row in d.iterrows()} for t, d in summ.items()}
sig = {}
for task, met in [('reg', 'R2'), ('clf', 'PRAUC')]:
    a = res[(res.task == task) & (res.model == 'full')][met].values
    for m in res.model.unique():
        b = res[(res.task == task) & (res.model == m)][met].values
        if m != 'full' and len(a) > 1 and (len(b) > 1):
            sig[f'{task}|{met}|full_vs_{m}'] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
R['significance_full_vs_other_welch_p'] = sig
save()
leak = []
for task in ['reg', 'clf']:
    for seed in SEEDS:
        m, _ = fit_sk('xgb', task, seed, Xp)
        sv, st = (sk_scores(m, task, Xp, va), sk_scores(m, task, Xp, te))
        yv = df.delay_w.values[va] if task == 'reg' else df.late.values[va]
        yt_ = df.delay_w.values[te] if task == 'reg' else df.late.values[te]
        r = reg_m(yt_, st) if task == 'reg' else clf_m(yt_, st, best_thr(yv, sv))
        r.update(model='xgb_with_post_shipment', task=task, seed=seed)
        leak.append(r)
        model, X, _ = train_nn('mlp', task, seed, fs='p')
        sv, st = (predict(model, X, va), predict(model, X, te))
        if task == 'reg':
            sv, st = (sv * s0 + m0, st * s0 + m0)
        else:
            sv, st = (1 / (1 + np.exp(-sv)), 1 / (1 + np.exp(-st)))
        r = reg_m(yt_, st) if task == 'reg' else clf_m(yt_, st, best_thr(yv, sv))
        r.update(model='mlp_with_post_shipment', task=task, seed=seed)
        leak.append(r)
lk = pd.DataFrame(leak)
lk.to_csv(f'{OUT}/leakage_sensitivity.csv', index=False)
R['leakage_sensitivity'] = {t: {m: {k: float(v) for k, v in g[['R2' if t == 'reg' else 'PRAUC']].mean().items()} for m, g in lk[lk.task == t].groupby('model')} for t in ['reg', 'clf']}
print(json.dumps(R['leakage_sensitivity'], indent=1))
save()
yv_r, yt_r = (df.delay_w.values[va], df.delay_w.values[te])
yv_c, yt_c = (df.late.values[va], df.late.values[te])
vt_ref = np.concatenate([ref_ns[va], ref_ns[te]])
vt_dlv = np.concatenate([dlv_ns[va], dlv_ns[te]])
nv = len(va)


def pool(i_test):
    r = ref_ns[te][i_test]
    m = (vt_dlv < r) & (vt_dlv >= r - WIN_NS)
    m[nv + i_test:] = False
    return np.where(m)[0]


def conf_eval(pv, pt, alpha):
    res_all = np.abs(np.concatenate([yv_r - pv, yt_r - pt]))
    n = len(va)
    q0 = np.quantile(res_all[:n], min(1, (1 - alpha) * (1 + 1 / n)), method='higher')
    cs = np.mean(np.abs(yt_r - pt) <= q0)
    cov = []
    wid = []
    for i in range(len(te)):
        p = pool(i)
        p = p if len(p) >= 50 else np.arange(n)
        q = np.quantile(res_all[p], min(1, (1 - alpha) * (1 + 1 / len(p))), method='higher')
        cov.append(abs(yt_r[i] - pt[i]) <= q)
        wid.append(2 * q)
    return dict(static_cov=float(cs), static_width=float(2 * q0), roll_cov=float(np.mean(cov)), roll_width=float(np.mean(wid)))


def ece(p, y, bins=10):
    o = np.argsort(p)
    return float(sum((len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in np.array_split(o, bins))))


def pq(p, y):
    p = np.clip(p, 1e-06, 1 - 1e-06)
    return dict(Brier=float(brier_score_loss(y, p)), ECE=ece(p, y), LogLoss=float(log_loss(y, p)), MeanPred=float(p.mean()), Prev=float(y.mean()), PRAUC=float(average_precision_score(y, p)))
lg = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / np.clip(1 - p, 1e-06, 1))


def platt_static(sv, st):
    m = LogisticRegression(C=1000000.0).fit(lg(sv).reshape(-1, 1), yv_c)
    return m.predict_proba(lg(st).reshape(-1, 1))[:, 1]


def platt_roll(sv, st):
    s_all = lg(np.concatenate([sv, st]))
    y_all = np.concatenate([yv_c, yt_c])
    out = np.zeros(len(te))
    for i in range(len(te)):
        p = pool(i)
        p = p if len(p) >= 50 and y_all[p].sum() >= 3 and ((1 - y_all[p]).sum() >= 3) else np.arange(nv)
        out[i] = LogisticRegression(C=1000000.0).fit(s_all[p].reshape(-1, 1), y_all[p]).predict_proba(s_all[nv + i].reshape(1, -1))[0, 1]
    return out
CAL = {'interval': {}, 'prob': {}}


def avg(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}
for label, rmodel, cmodel in [('PharmaChain-Guard (full)', 'full', 'full'), ('XGBoost + history', 'xgb_hist', 'xgb_hist'), ('Linear + history', 'linear_hist', 'linear_hist')]:
    sds = SEEDS if rmodel in ('full', 'xgb_hist') else [0]
    for a in (0.1, 0.2):
        CAL['interval'][f'{label}|{a}'] = avg([conf_eval(*PRED[rmodel, 'reg', s], a) for s in sds])
    probs = {'raw': [], 'platt_static': [], 'platt_rolling': [], 'regression_gauss_rolling': []}
    for s in sds:
        sv, st = PRED[cmodel, 'clf', s]
        probs['raw'].append(pq(st, yt_c))
        probs['platt_static'].append(pq(platt_static(sv, st), yt_c))
        probs['platt_rolling'].append(pq(platt_roll(sv, st), yt_c))
        rv, rt = PRED[rmodel, 'reg', s]
        sd = np.std(yv_r - rv)
        gv, gt = (1 - norm.cdf((0 - rv) / sd), 1 - norm.cdf((0 - rt) / sd))
        probs['regression_gauss_rolling'].append(pq(platt_roll(gv, gt), yt_c))
    CAL['prob'][label] = {k: avg(v) for k, v in probs.items()}
R['calibration'] = CAL
print(json.dumps(CAL, indent=1)[:2500])
save()
model, X, _ = train_nn('full', 'reg', 0)
canon = lambda r: json.dumps(r, sort_keys=True, separators=(',', ':')).encode()


def model_digest(mdl):
    h = hashlib.sha256()
    for k in sorted(mdl.state_dict()):
        h.update(k.encode())
        h.update(mdl.state_dict()[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def input_digest(Xm, Sq, Nd, i):
    h = hashlib.sha256()
    h.update(Xm[i].tobytes())
    h.update(Sq[i].tobytes())
    h.update(Nd[i].tobytes())
    return h.hexdigest()
MD = model_digest(model)
pt_ = predict(model, X, te) * s0 + m0
pv_ = predict(model, X, va) * s0 + m0
q90 = float(np.quantile(np.abs(yv_r - pv_), min(1, 0.9 * (1 + 1 / len(va))), method='higher'))
sdv = float(np.std(yv_r - pv_))
N = len(te)
H0 = b'\x00' * 32
t0 = time.perf_counter()
recs = []
for j, i in enumerate(te):
    p = float(pt_[j])
    recs.append(dict(idx=int(i), input_sha=input_digest(X, SEQ, NID, i), pred=round(p, 5), lo=round(p - q90, 5), hi=round(p + q90, 5), p_late=round(float(1 - norm.cdf((0 - p) / sdv)), 6), model_sha=MD))
t_build = time.perf_counter() - t0


def commit(rs):
    d = []
    prev = H0
    for r in rs:
        prev = hashlib.sha256(canon(r) + prev).digest()
        d.append(prev)
    return d


def chain_ok(rs, d, head=None):
    prev = H0
    for i, r in enumerate(rs):
        if hashlib.sha256(canon(r) + prev).digest() != d[i]:
            return False
        prev = d[i]
    return head is None or d[-1] == head


def replay_ok(rs, Xm, Sq, Nd, mdl, tol=0.001):
    if rs[0]['model_sha'] != model_digest(mdl):
        return False
    p = predict(mdl, Xm, np.array([r['idx'] for r in rs])) * s0 + m0
    return all((input_digest(Xm, Sq, Nd, r['idx']) == r['input_sha'] and abs(float(p[j]) - r['pred']) <= tol for j, r in enumerate(rs)))
t0 = time.perf_counter()
dg = commit(recs)
t_commit = time.perf_counter() - t0
head = dg[-1]
t0 = time.perf_counter()
ok_chain = chain_ok(recs, dg, head)
t_cv = time.perf_counter() - t0
t0 = time.perf_counter()
ok_rep = replay_ok(recs, X, SEQ, NID, model)
t_rp = time.perf_counter() - t0
t0 = time.perf_counter()
predict(model, X, te[:256])
t_inf = (time.perf_counter() - t0) / min(256, N)
random.seed(0)
T = min(300, N)
sc = {}


def forge(rs, k):
    rs = [dict(r) for r in rs]
    rs[k]['pred'] = round(rs[k]['pred'] + random.choice([-1, 1]) * random.uniform(0.5, 5), 5)
    return rs
rows = []
for _ in range(T):
    k = random.randrange(N)
    m_ = forge(recs, k)
    rows.append((not chain_ok(m_, dg), not chain_ok(m_, dg, head), not replay_ok(m_, X, SEQ, NID, model)))
sc['S1_alter_score'] = [int(sum((r[i] for r in rows))) for i in range(3)]
rows = []
for _ in range(T):
    k = random.randrange(N)
    m_ = forge(recs, k)
    d2 = commit(m_)
    rows.append((not chain_ok(m_, d2), not chain_ok(m_, d2, head), not replay_ok(m_, X, SEQ, NID, model)))
sc['S2_alter_score_and_recompute_chain'] = [int(sum((r[i] for r in rows))) for i in range(3)]
rows = []
for _ in range(T):
    k = random.randrange(N)
    Sq2 = SEQ.copy()
    Sq2[te[k], -1, 1] += random.uniform(0.2, 2)
    rows.append((not chain_ok(recs, dg), not chain_ok(recs, dg, head), input_digest(X, Sq2, NID, te[k]) != recs[k]['input_sha']))
sc['S3_poison_input'] = [int(sum((r[i] for r in rows))) for i in range(3)]
rows = []
T4 = 50
for _ in range(T4):
    m2 = copy.deepcopy(model)
    ps = list(m2.parameters())
    pp = ps[random.randrange(len(ps))]
    with torch.no_grad():
        pp.view(-1)[random.randrange(pp.numel())] += random.uniform(0.01, 0.1)
    rows.append((not chain_ok(recs, dg), not chain_ok(recs, dg, head), not replay_ok(recs[:300], X, SEQ, NID, m2)))
sc['S4_modify_model'] = [int(sum((r[i] for r in rows))) for i in range(3)]
R['verifiable_scoring'] = dict(n_records=N, trials=T, trials_model=T4, untampered_chain_ok=bool(ok_chain), untampered_replay_ok=bool(ok_rep), scenarios=sc, columns=['chain_only', 'chain_anchored_head', 'replay_audit'], record_build_us=t_build / N * 1000000.0, commit_us=t_commit / N * 1000000.0, chain_verify_us=t_cv / N * 1000000.0, replay_us=t_rp / N * 1000000.0, inference_us=t_inf * 1000000.0, record_bytes=int(np.mean([len(canon(r)) for r in recs])))
print(json.dumps(R['verifiable_scoring'], indent=1))
save()


def present(s):
    return s.notna() & (s.astype(str).str.lower().isin(['unknown', 'nan', 'none', '', 'n/a']) == False)
rules = {'R1_product_name': present(df.desc) & present(df.molecule), 'R2_strength_and_dosage_form': present(df.dosage) & present(df.form), 'R3_quantity_and_pack_size': df.qty.notna() & df.pack.notna(), 'R4_trading_partners_vendor_and_destination': present(df.vendor) & present(df.country), 'R5_transaction_dates': df.sched.notna() & df.deliv.notna()}
Rm = pd.DataFrame(rules)
C_i = Rm.all(axis=1)
dscsa = {'n_shipments': int(len(df)), 'rule_pass_rate': {k: float(v.mean()) for k, v in rules.items()}, 'all_testable_rules_pass_rate': float(C_i.mean()), 'not_testable_dataset_has_no_field': ['NDC', 'lot_number', 'expiration_date', 'transaction_statement', 'trading_partner_addresses'], 'note': 'DSCSA-oriented completeness checks on analog fields only; a pass is not a legal determination of DSCSA compliance.'}
recs_c = [dict(idx=int(i), rules={k: bool(Rm.iloc[i][k]) for k in rules}, C=bool(C_i.iloc[i])) for i in range(min(len(df), 5000))]
dc = commit(recs_c)
det = 0
Tn = 300
for _ in range(Tn):
    k = random.randrange(len(recs_c))
    m_ = [dict(r) for r in recs_c]
    m_[k]['rules'] = dict(m_[k]['rules'])
    key = random.choice(list(rules))
    m_[k]['rules'][key] = not m_[k]['rules'][key]
    det += not chain_ok(m_, dc)
dscsa['tamper_flip_rule_outcome_detected'] = f'{det}/{Tn}'
R['dscsa_checks'] = dscsa
print(json.dumps(dscsa, indent=1))
save()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mtick
from sklearn.metrics import roc_curve
import networkx as nx
FIG = f'{OUT}/figures'
os.makedirs(FIG, exist_ok=True)
CAPS = {}
OKABE = {'blue': '#0072B2', 'orange': '#D55E00', 'green': '#009E73', 'pink': '#CC79A7', 'yellow': '#E69F00', 'sky': '#56B4E9', 'black': '#222222', 'grey': '#8C8C8C'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8, 'grid.linewidth': 0.4, 'grid.alpha': 0.35, 'axes.grid': True, 'axes.axisbelow': True, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 120})


def panel(ax, l):
    ax.text(-0.14, 1.07, f'({l})', transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')


def savefig(fig, name, cap):
    fig.savefig(f'{FIG}/{name}.png', dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(f'{FIG}/{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    CAPS[name] = cap
    print('figure saved:', name)


def safe(fn):
    try:
        fn()
    except Exception as e:
        plt.close('all')
        print(f'!! figure {fn.__name__} skipped: {type(e).__name__}: {e}')
NAMES = {'mean': 'Training-set baseline', 'linear': 'Linear / Logistic', 'linear_hist': 'Linear / Logistic + history', 'rf': 'Random forest', 'rf_hist': 'Random forest + history', 'xgb': 'XGBoost', 'xgb_hist': 'XGBoost + history', 'mlp': 'MLP', 'mlp_hist': 'MLP + history', 'no_graph': 'GRU + features (no graph)', 'no_temporal': 'GNN + features (no temporal)', 'no_fusion': 'GNN + GRU (no raw features)', 'full': 'PharmaChain-Guard (full)'}
split_lab = np.array(['Purged'] * len(df), dtype=object)
split_lab[tr] = 'Train'
split_lab[va] = 'Validation'
split_lab[te] = 'Test'
SC = {'Train': OKABE['blue'], 'Validation': OKABE['yellow'], 'Test': OKABE['orange'], 'Purged': OKABE['grey']}


def pretty_model(m):
    return NAMES.get(m, m)


def fig1_data():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    a, b, c, d = axs.ravel()
    mon = df.ref.dt.to_period('M').astype(str)
    ct = pd.crosstab(mon, split_lab).reindex(columns=['Train', 'Validation', 'Test', 'Purged']).fillna(0)
    x = np.arange(len(ct))
    bot = np.zeros(len(ct))
    for s in ct.columns:
        a.bar(x, ct[s].values, bottom=bot, width=1.0, color=SC[s], label=s, linewidth=0)
        bot += ct[s].values
    step = max(1, len(ct) // 8)
    a.set_xticks(x[::step])
    a.set_xticklabels([ct.index[i][:4] for i in x[::step]])
    a.set_ylabel('Shipments per month')
    a.set_xlabel('Order year')
    a.set_ylim(0, max(bot) * 1.32)
    a.legend(frameon=False, ncol=4, loc='upper left', fontsize=6.8, columnspacing=0.9, handlelength=1.2)
    a.set_title('Chronological split (purged)')
    panel(a, 'a')
    lo, hi = (R['targets']['winsor_low'], R['targets']['winsor_high'])
    dd = df.delay.clip(lo, hi)
    bins = np.linspace(lo, hi, 60)
    b.hist(dd[dd <= 0], bins=bins, color=OKABE['sky'], label='On time or early')
    b.hist(dd[dd > 0], bins=bins, color=OKABE['orange'], label='Late')
    b.axvline(0, color='k', lw=0.8, ls='--')
    b.set_xlabel('Delivery delay (days, winsorized 1-99%)')
    b.set_ylabel('Shipments')
    b.legend(frameon=False)
    b.set_title(f'Delay distribution (late share {100 * df.late.mean():.1f}%)')
    panel(b, 'b')
    for ax, k, ttl, l in [(c, 'mode', 'Late rate by shipment mode', 'c'), (d, 'group', 'Late rate by product group', 'd')]:
        g = df.groupby(k).late.agg(['mean', 'count']).sort_values('count', ascending=False).head(6).iloc[::-1]
        ax.barh(g.index, 100 * g['mean'], color=OKABE['blue'])
        for i, (m_, n_) in enumerate(zip(g['mean'], g['count'])):
            ax.text(100 * m_ + 0.8, i, f'n={n_:,}', va='center', fontsize=6.5)
        ax.set_xlabel('Late deliveries (%)')
        ax.set_title(ttl)
        ax.set_xlim(0, max(5, 100 * g['mean'].max() * 1.25))
        panel(ax, l)
    fig.tight_layout()
    savefig(fig, 'fig1_data_overview', 'Overview of the SCMS delivery data. (a) Shipments per order month by split; training rows whose outcome arrives after the split date are purged. (b) Distribution of delivery delay relative to the scheduled date. (c,d) Share of late deliveries by shipment mode and product group (n = number of shipments).')


def fig2_graph():
    cnt = {t: df[t].iloc[tr].value_counts() for t in node_types}
    top = {'country': 12, 'vendor': 12, 'site': 10}
    sel = {t: list(cnt[t].index[:top[t]]) for t in node_types}
    G = nx.Graph()
    W = {}
    for i in tr:
        c, v, s_ = (df.country.iloc[i], df.vendor.iloc[i], df.site.iloc[i])
        for (ta, a_), (tb, b_) in ((('country', c), ('vendor', v)), (('country', c), ('site', s_)), (('vendor', v), ('site', s_))):
            if a_ in sel[ta] and b_ in sel[tb]:
                W[(ta, a_), (tb, b_)] = W.get(((ta, a_), (tb, b_)), 0) + 1
    thr_ = np.quantile(list(W.values()), 0.6) if W else 0
    for (u, v), w in W.items():
        if w >= thr_:
            G.add_edge(u, v, weight=w)
    for t in node_types:
        for n_ in sel[t]:
            G.add_node((t, n_))
    pos = nx.spring_layout(G, seed=3, k=1.1 / np.sqrt(max(1, len(G))), weight='weight', iterations=200)
    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    ax.axis('off')
    ax.grid(False)
    ew = np.array([G[u][v]['weight'] for u, v in G.edges()])
    if len(ew):
        nx.draw_networkx_edges(G, pos, ax=ax, width=0.3 + 2.2 * np.log1p(ew) / np.log1p(ew.max()), edge_color='#9a9a9a', alpha=0.45)
    colors = {'country': OKABE['blue'], 'vendor': OKABE['orange'], 'site': OKABE['green']}
    shapes = {'country': 'o', 'vendor': 's', 'site': '^'}
    for t in node_types:
        nodes = [n for n in G.nodes if n[0] == t]
        sz = [60 + 260 * np.log1p(cnt[t][n[1]]) / np.log1p(cnt[t].max()) for n in nodes]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_size=sz, node_color=colors[t], node_shape=shapes[t], ax=ax, edgecolors='white', linewidths=0.6, label={'country': 'Destination country', 'vendor': 'Vendor', 'site': 'Manufacturing site'}[t])
    nx.draw_networkx_labels(G, pos, labels={n: n[1][:16] for n in G.nodes}, font_size=5.2, ax=ax)
    ax.legend(frameon=False, loc='lower left', markerscale=0.6)
    ax.set_title('Entity graph used by the relational module (frequent training-set entities; strongest 40% of links)')
    fig.tight_layout()
    savefig(fig, 'fig2_entity_graph', 'Entity graph of the relational module, built from training shipments only. Nodes are destination countries, vendors and manufacturing sites (size = number of shipments); edges link entities that appear in the same shipment (width = number of shipments). Only the most frequent entities are drawn.')


def dot_panel(ax, task, met, title, base=None):
    d = res[res.task == task].groupby('model')[met].agg(['mean', 'std']).fillna(0).sort_values('mean')
    d = d[d.index != 'mean']
    ypos = np.arange(len(d))
    cols = [OKABE['orange'] if m == 'full' else OKABE['sky'] if m.endswith('_hist') else OKABE['blue'] for m in d.index]
    ax.hlines(ypos, d['mean'].min() - 0.02, d['mean'], color='#dddddd', lw=0.8)
    ax.errorbar(d['mean'], ypos, xerr=d['std'], fmt='none', ecolor='k', elinewidth=0.8, capsize=2)
    ax.scatter(d['mean'], ypos, c=cols, s=34, zorder=3, edgecolor='white', linewidth=0.5)
    for i, m in enumerate(d.index):
        v = res[(res.task == task) & (res.model == m)][met].values
        ax.scatter(v, np.full(len(v), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(v)), s=5, color='k', alpha=0.35, zorder=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([pretty_model(m) for m in d.index])
    ax.set_xlabel(title)
    if base is not None:
        ax.axvline(base, color=OKABE['grey'], ls=':', lw=1)


def fig3_models():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.8))
    dot_panel(a, 'reg', 'R2', 'Test $R^2$ (delay)')
    a.set_title('Delay regression')
    panel(a, 'a')
    dot_panel(b, 'clf', 'PRAUC', 'Test PR-AUC (late delivery)', base=R['targets']['late_prevalence']['test'])
    b.set_title('Late-delivery classification')
    b.set_yticklabels([])
    panel(b, 'b')
    h = [plt.Line2D([], [], marker='o', ls='', color=c, label=l) for c, l in [(OKABE['blue'], 'Static features'), (OKABE['sky'], 'With history features'), (OKABE['orange'], 'PharmaChain-Guard')]]
    a.legend(handles=h, frameon=False, loc='lower right')
    fig.tight_layout()
    savefig(fig, 'fig3_model_comparison', 'Test-set comparison of all models over five seeds (mean and standard deviation; small dots are individual seeds). The dotted line in (b) is the prevalence of late deliveries, i.e. the PR-AUC of a constant predictor.')


def fig4_ablation():
    order = ['full', 'no_graph', 'no_temporal', 'no_fusion', 'mlp', 'mlp_hist']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ax, (task, met, ttl, l) in zip(axs, [('reg', 'R2', 'Test $R^2$ (delay)', 'a'), ('clf', 'PRAUC', 'Test PR-AUC (late)', 'b')]):
        data = [res[(res.task == task) & (res.model == m)][met].values for m in order]
        bp = ax.boxplot(data, vert=True, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color='k'))
        for patch, m in zip(bp['boxes'], order):
            patch.set_facecolor(OKABE['orange'] if m == 'full' else OKABE['sky'])
            patch.set_alpha(0.8)
        for i, v in enumerate(data):
            ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(1).uniform(-0.1, 0.1, len(v)), v, s=8, color='k', alpha=0.5, zorder=3)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(['Full', 'No graph', 'No temporal', 'No raw\nfeatures', 'MLP', 'MLP +\nhistory'], fontsize=7)
        ax.set_ylabel(ttl)
        panel(ax, l)
        ymax = max((np.max(v) for v in data))
        for i, m in enumerate(order[1:], start=2):
            p = R['significance_full_vs_other_welch_p'].get(f'{task}|{met}|full_vs_{m}')
            if p is not None:
                ax.text(i, ymax, f'p={p:.2f}', ha='center', va='bottom', fontsize=6.5)
    fig.tight_layout()
    savefig(fig, 'fig4_ablation', 'Ablation of the analytical modules over five seeds. Boxes show the interquartile range, dots individual seeds, and p-values are Welch t-tests against the full model.')


def fig5_quality():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
    a, b, c, d = axs.ravel()
    sv, st = PRED['full', 'reg', 0]
    hb = a.hexbin(yt_r, st, gridsize=30, cmap='viridis', mincnt=1, bins='log')
    lim = [min(yt_r.min(), st.min()), max(yt_r.max(), st.max())]
    a.plot(lim, lim, 'w--', lw=0.8)
    a.set_xlabel('Observed delay (days)')
    a.set_ylabel('Predicted delay (days)')
    a.set_title('PharmaChain-Guard (test set)')
    a.grid(False)
    panel(a, 'a')
    fig.colorbar(hb, ax=a, label='log$_{10}$ count', fraction=0.046, pad=0.02)
    for m, col in [('full', OKABE['orange']), ('xgb_hist', OKABE['blue'])]:
        r_ = yt_r - PRED[m, 'reg', 0][1]
        b.hist(r_, bins=40, alpha=0.55, color=col, label=pretty_model(m), density=True)
    b.axvline(0, color='k', lw=0.8)
    b.set_xlabel('Residual (observed - predicted, days)')
    b.set_ylabel('Density')
    b.legend(frameon=False)
    b.set_title('Residual distribution')
    panel(b, 'b')
    for m, col in [('full', OKABE['orange']), ('xgb_hist', OKABE['blue']), ('linear_hist', OKABE['green']), ('mlp', OKABE['pink'])]:
        s_ = PRED[m, 'clf', 0][1]
        p, r, _ = precision_recall_curve(yt_c, s_)
        c.plot(r, p, color=col, label=pretty_model(m), lw=1.3)
        fpr, tpr, _ = roc_curve(yt_c, s_)
        d.plot(fpr, tpr, color=col, lw=1.3)
    c.axhline(yt_c.mean(), color=OKABE['grey'], ls=':')
    c.set_xlabel('Recall')
    c.set_ylabel('Precision')
    c.set_title('Precision-recall curves')
    c.legend(frameon=False, fontsize=6.5)
    panel(c, 'c')
    d.plot([0, 1], [0, 1], color=OKABE['grey'], ls=':')
    d.set_xlabel('False-positive rate')
    d.set_ylabel('True-positive rate')
    d.set_title('ROC curves')
    panel(d, 'd')
    fig.tight_layout()
    savefig(fig, 'fig5_prediction_quality', 'Prediction quality on the test period (seed 0). (a) Predicted versus observed delivery delay for the full model. (b) Residual distributions of the full model and the XGBoost model with history features. (c,d) Precision-recall and ROC curves for late-delivery classification; the dotted line in (c) is the prevalence.')


def cov_series(pv, pt, alpha):
    res_all = np.abs(np.concatenate([yv_r - pv, yt_r - pt]))
    n = len(va)
    q0 = np.quantile(res_all[:n], min(1, (1 - alpha) * (1 + 1 / n)), method='higher')
    cs = np.abs(yt_r - pt) <= q0
    cr = []
    for i in range(len(te)):
        p = pool(i)
        p = p if len(p) >= 50 else np.arange(n)
        q = np.quantile(res_all[p], min(1, (1 - alpha) * (1 + 1 / len(p))), method='higher')
        cr.append(abs(yt_r[i] - pt[i]) <= q)
    return (cs, np.array(cr))


def fig6_calibration():
    sv, st = PRED['full', 'clf', 0]
    ps, pr_ = (platt_static(sv, st), platt_roll(sv, st))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
    a, b, c, d = axs.ravel()
    for p_, lab, col in [(st, 'Raw score', OKABE['grey']), (ps, 'Static Platt scaling', OKABE['blue']), (pr_, 'Rolling recalibration', OKABE['orange'])]:
        o = np.argsort(p_)
        bins = np.array_split(o, 10)
        a.plot([p_[b_].mean() for b_ in bins], [yt_c[b_].mean() for b_ in bins], 'o-', color=col, label=f'{lab} (ECE {ece(np.clip(p_, 1e-06, 1 - 1e-06), yt_c):.3f})', lw=1.2, ms=3.5)
    a.plot([0, 1], [0, 1], 'k:', lw=0.8)
    a.set_xlabel('Mean predicted probability')
    a.set_ylabel('Observed late share')
    a.legend(frameon=False, fontsize=6.5)
    a.set_title('Reliability diagram (test)')
    panel(a, 'a')
    mon = df.ref.iloc[te].dt.to_period('Q').astype(str).values
    T_ = pd.DataFrame({'q': mon, 'obs': yt_c, 'raw': st, 'static': ps, 'roll': pr_}).groupby('q').mean()
    x = np.arange(len(T_))
    b.plot(x, T_.obs, 'k-o', ms=3, label='Observed')
    b.plot(x, T_.raw, color=OKABE['grey'], label='Raw')
    b.plot(x, T_.static, color=OKABE['blue'], label='Static Platt')
    b.plot(x, T_.roll, color=OKABE['orange'], label='Rolling')
    b.set_xticks(x[::max(1, len(x) // 6)])
    b.set_xticklabels(T_.index[::max(1, len(x) // 6)], rotation=30, fontsize=6.5)
    b.set_ylabel('Late share / mean probability')
    b.legend(frameon=False, fontsize=6.5)
    b.set_title('Tracking the late share over time')
    panel(b, 'b')
    rv, rt = PRED['full', 'reg', 0]
    cs, cr = cov_series(rv, rt, 0.1)
    Q = pd.DataFrame({'q': mon, 'static': cs, 'roll': cr}).groupby('q').mean() * 100
    c.plot(x, Q.static, '-o', color=OKABE['blue'], ms=3, label='Static conformal')
    c.plot(x, Q.roll, '-o', color=OKABE['orange'], ms=3, label='Rolling conformal')
    c.axhline(90, color='k', ls='--', lw=0.8, label='Nominal 90%')
    c.set_xticks(x[::max(1, len(x) // 6)])
    c.set_xticklabels(Q.index[::max(1, len(x) // 6)], rotation=30, fontsize=6.5)
    c.set_ylabel('Interval coverage (%)')
    c.legend(frameon=False, fontsize=6.5)
    c.set_title('Conformal coverage over time (90% nominal)')
    panel(c, 'c')
    I = R['calibration']['interval']['PharmaChain-Guard (full)|0.1']
    J = R['calibration']['interval']['PharmaChain-Guard (full)|0.2']
    w = 0.35
    d.bar([0 - w / 2, 1 - w / 2], [100 * I['static_cov'], 100 * J['static_cov']], w, color=OKABE['blue'], label='Static')
    d.bar([0 + w / 2, 1 + w / 2], [100 * I['roll_cov'], 100 * J['roll_cov']], w, color=OKABE['orange'], label='Rolling')
    for xx, v in zip([0 - w / 2, 0 + w / 2, 1 - w / 2, 1 + w / 2], [100 * I['static_cov'], 100 * I['roll_cov'], 100 * J['static_cov'], 100 * J['roll_cov']]):
        d.text(xx, v + 0.5, f'{v:.1f}', ha='center', fontsize=6.5)
    d.plot([-0.45, 0.45], [90, 90], 'k--', lw=0.8)
    d.plot([0.55, 1.45], [80, 80], 'k--', lw=0.8)
    d.set_xticks([0, 1])
    d.set_xticklabels(['Nominal 90%', 'Nominal 80%'])
    d.set_ylim(60, 100)
    d.set_ylabel('Test coverage (%)')
    d.legend(frameon=False, fontsize=6.5)
    d.set_title('Overall coverage (5 seeds)')
    panel(d, 'd')
    fig.tight_layout()
    savefig(fig, 'fig6_calibration', 'Calibrated uncertainty under temporal shift (full model). (a) Reliability diagram of the raw class-weighted score, static Platt scaling and rolling recalibration. (b) Quarterly late share and mean predicted probability. (c) Quarterly coverage of nominal 90% conformal intervals, calibrated once (static) or on a rolling window. (d) Overall test coverage averaged over five seeds; dashed lines are the nominal levels.')


def fig7_vsr():
    V = R['verifiable_scoring']
    sc_ = V['scenarios']
    names = ['Alter stored score\n(chain intact)', 'Alter score and\nrecompute chain', 'Poison source\ninput', 'Modify model\nweight']
    keys = ['S1_alter_score', 'S2_alter_score_and_recompute_chain', 'S3_poison_input', 'S4_modify_model']
    trials = [V['trials'], V['trials'], V['trials'], V['trials_model']]
    M = np.array([[100 * sc_[k][j] / t for j in range(3)] for k, t in zip(keys, trials)])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={'width_ratios': [1.15, 1]})
    im = a.imshow(M, cmap='YlGn', vmin=0, vmax=100, aspect='auto')
    a.grid(False)
    for i in range(4):
        for j in range(3):
            a.text(j, i, f'{sc_[keys[i]][j]}/{trials[i]}', ha='center', va='center', fontsize=7.5, color='k' if M[i, j] < 70 else 'white', fontweight='bold')
    a.set_xticks(range(3))
    a.set_xticklabels(['Chain\nonly', 'Chain +\nanchored head', 'Replay\naudit'])
    a.set_yticks(range(4))
    a.set_yticklabels(names)
    a.set_title('Tamper detection (detected / trials)')
    panel(a, 'a')
    a.spines[:].set_visible(False)
    lab = ['Model\ninference', 'Record\nbuild', 'Chain\ncommit', 'Chain\nverification', 'Replay\naudit']
    val = [V['inference_us'], V['record_build_us'], V['commit_us'], V['chain_verify_us'], V['replay_us']]
    b.bar(range(5), val, color=[OKABE['grey'], OKABE['blue'], OKABE['blue'], OKABE['blue'], OKABE['orange']])
    b.set_yscale('log')
    b.set_ylim(top=max(val) * 4)
    b.set_xticks(range(5))
    b.set_xticklabels(lab, fontsize=6.8)
    b.set_ylabel('Time per record ($\\mu$s, log scale)')
    for i, v in enumerate(val):
        b.text(i, v * 1.15, f'{v:.1f}', ha='center', fontsize=6.8)
    b.set_title('Overhead (single CPU)')
    panel(b, 'b')
    fig.tight_layout()
    savefig(fig, 'fig7_verifiable_scoring', 'Verifiable scoring record. (a) Number of tampering trials detected by hash-chain verification, chain verification against an anchored head digest, and replay of the score. (b) Measured time per record.')


def fig8_leakage():
    lk_ = pd.read_csv(f'{OUT}/leakage_sensitivity.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for ax, (task, met, ttl, l) in zip(axs, [('reg', 'R2', 'Test $R^2$ (delay)', 'a'), ('clf', 'PRAUC', 'Test PR-AUC (late)', 'b')]):
        pairs = [('XGBoost', 'xgb', 'xgb_with_post_shipment'), ('MLP', 'mlp', 'mlp_with_post_shipment')]
        w = 0.35
        for i, (nm, a_, b_) in enumerate(pairs):
            va_ = res[(res.task == task) & (res.model == a_)][met]
            vb = lk_[(lk_.task == task) & (lk_.model == b_)][met]
            ax.bar(i - w / 2, va_.mean(), w, yerr=va_.std(), color=OKABE['blue'], capsize=2, label='Pre-shipment inputs' if i == 0 else None)
            ax.bar(i + w / 2, vb.mean(), w, yerr=vb.std(), color=OKABE['orange'], capsize=2, label='+ weight, freight, insurance' if i == 0 else None)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['XGBoost', 'MLP'])
        ax.set_ylabel(ttl)
        panel(ax, l)
    axs[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    savefig(fig, 'fig8_leakage_sensitivity', 'Effect of adding variables that are known only after shipment (weight, freight cost, insurance) to the order-time inputs. Bars show test performance (mean and standard deviation over five seeds).')


def perm_group():
    g = {}
    names_ = list(cat_df.columns)
    idx_num = list(range(numz.shape[1]))
    g['Order size, value, price'] = [0, 1, 2]
    g['Planned lead time, season'] = [3, 4]
    for c in CATS:
        g[c.replace('_', ' ').capitalize()] = [numz.shape[1] + i for i, n_ in enumerate(names_) if n_.startswith(c + '_')]
    ytrue = df.delay_w.values[te]
    base = mean_absolute_error(ytrue, predict(model, Xs, te) * s0 + m0)
    rng = np.random.default_rng(0)
    out = {}

    def pred_arr(Xm, Sq, Nd):
        model.eval()
        with torch.no_grad():
            return model(torch.tensor(Xm[te]), torch.tensor(Sq[te]), torch.tensor(Nd[te])).numpy() * s0 + m0
    for name, cols in list(g.items()) + [('Vendor history (GRU input)', None), ('Entity graph (GNN nodes)', None)]:
        d = []
        for _ in range(5):
            Xm, Sq, Nd = (Xs.copy(), SEQ.copy(), NID.copy())
            p = rng.permutation(te)
            if name.startswith('Vendor history'):
                Sq[te] = SEQ[p]
            elif name.startswith('Entity graph'):
                Nd[te] = NID[p]
            elif cols:
                Xm[np.ix_(te, cols)] = Xs[np.ix_(p, cols)]
            d.append(mean_absolute_error(ytrue, pred_arr(Xm, Sq, Nd)) - base)
        out[name] = float(np.mean(d))
    return out


def fig9_importance():
    imp = perm_group()
    R['group_permutation_importance_mae_days'] = imp
    s_ = pd.Series(imp).sort_values()
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    cols = [OKABE['orange'] if n_.startswith(('Vendor history', 'Entity graph')) else OKABE['blue'] for n_ in s_.index]
    ax.barh(s_.index, s_.values, color=cols)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('Increase in test MAE when the block is permuted (days)')
    ax.set_title('What the full model relies on')
    fig.tight_layout()
    savefig(fig, 'fig9_feature_group_importance', 'Permutation importance of input blocks for the full model on the test period (five repetitions). Orange bars are the relational (graph) and temporal (vendor history) inputs of PharmaChain-Guard.')


def fig10_dscsa():
    D_ = R['dscsa_checks']
    labs = ['Product name', 'Strength and\ndosage form', 'Quantity and\npack size', 'Trading partners\n(vendor, country)', 'Transaction\ndates']
    vals = [100 * v for v in D_['rule_pass_rate'].values()]
    nt = ['NDC', 'Lot number', 'Expiry date', 'Transaction\nstatement']
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.bar(range(5), vals, color=OKABE['green'])
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=7)
    ax.bar(range(5, 5 + len(nt)), [100] * len(nt), color='white', edgecolor=OKABE['grey'], hatch='///', linewidth=0.8)
    for i in range(len(nt)):
        ax.text(5 + i, 50, 'field not\nin dataset', ha='center', va='center', fontsize=6.5, color=OKABE['grey'])
    ax.set_xticks(range(5 + len(nt)))
    ax.set_xticklabels(labs + nt, fontsize=6.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Shipments passing the rule (%)')
    ax.set_title(f"DSCSA-oriented completeness checks (all testable rules passed by {100 * D_['all_testable_rules_pass_rate']:.1f}% of shipments)")
    fig.tight_layout()
    savefig(fig, 'fig10_dscsa_checks', 'DSCSA-oriented completeness checks on analog fields. Green bars: share of shipments whose record contains the field group. Hatched bars: DSCSA transaction-information elements that do not exist in this dataset and therefore cannot be tested. A pass is not a legal determination of compliance.')
for f in [fig1_data, fig2_graph, fig3_models, fig4_ablation, fig5_quality, fig6_calibration, fig7_vsr, fig8_leakage, fig9_importance, fig10_dscsa]:
    safe(f)
open(f'{FIG}/figure_captions.txt', 'w').write('\n\n'.join((f'{k}: {v}' for k, v in CAPS.items())))
save()
zp = 'results_scms.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(OUT):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), OUT))
print('Saved', zp)
