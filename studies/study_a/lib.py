import numpy as np, pandas as pd, torch, torch.nn as nn, time, json, os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, roc_auc_score, average_precision_score, precision_recall_curve, f1_score, precision_score, recall_score, accuracy_score, matthews_corrcoef
torch.set_num_threads(1)
D = os.environ.get('SCM_DATA', './dataset/')
ALL9 = ['trade_volume_tonnes', 'freight_cost_usd', 'container_availability_index', 'port_congestion_index', 'fuel_cost_index', 'commodity_price_index', 'weather_disruption_score', 'geopolitical_risk_score', 'carbon_emissions_tonnes']
import os as _os
EXCL = ('container_availability_index', 'carbon_emissions_tonnes', 'freight_cost_usd')
DYN = ALL9 if _os.environ.get('FEATSET') == 'all9' else [f for f in ALL9 if f not in EXCL]


def set_features(extra=()):
    DYN[:] = [f for f in ALL9 if f not in EXCL or f in extra]
    return list(DYN)
K = 10
METH = ['Air', 'Rail', 'Road', 'Sea']


def load_raw():
    op = pd.read_csv(D + 'weekly_route_operations.csv', parse_dates=['date'])
    tr = pd.read_csv(D + 'trade_routes.csv')
    cm = pd.read_csv(D + 'commodity_market.csv', parse_dates=['date'])
    cmeta = pd.read_csv(D + 'country_metadata.csv')
    return (op, tr, cm, cmeta)


class Data:

    def __init__(s, train_end):
        op, tr, cm, cmeta = load_raw()
        s.weeks = np.sort(op.date.unique())
        s.W = len(s.weeks)
        s.routes = sorted(op.route_id.unique())
        s.R = len(s.routes)
        wi = {d: i for i, d in enumerate(s.weeks)}
        ri = {r: i for i, r in enumerate(s.routes)}
        op['w'] = op.date.map(wi)
        op['r'] = op.route_id.map(ri)
        s.Dyn_raw = np.zeros((s.W, s.R, len(DYN)), np.float32)
        s.delay = np.zeros((s.W, s.R), np.float32)
        s.status = np.empty((s.W, s.R), object)
        s.Dyn_raw[op.w, op.r] = op[DYN].values
        s.delay[op.w, op.r] = op.shipping_delay_days.values
        s.status[op.w, op.r] = op.route_status.values
        s.mu = s.Dyn_raw[:train_end].reshape(-1, len(DYN)).mean(0)
        s.sd = s.Dyn_raw[:train_end].reshape(-1, len(DYN)).std(0)
        s.Dyn = (s.Dyn_raw - s.mu) / s.sd
        z = s.Dyn[:train_end].reshape(-1, len(DYN))
        s.zmin, s.zmax = (z.min(0), z.max(0))
        s.Dyn = np.clip(s.Dyn, s.zmin, s.zmax).astype(np.float32)
        tr = tr.set_index('route_id').loc[s.routes]
        cs = sorted(set(tr.origin_country) | set(tr.destination_country))
        ci = {c: i for i, c in enumerate(cs)}
        s.C = len(cs)
        s.o = np.array([ci[c] for c in tr.origin_country])
        s.d = np.array([ci[c] for c in tr.destination_country])
        st = np.concatenate([((tr[['distance_km', 'estimated_transit_days']] - tr[['distance_km', 'estimated_transit_days']].mean()) / tr[['distance_km', 'estimated_transit_days']].std()).values, np.stack([(tr.shipping_method == m).values.astype(float) for m in METH], 1)], 1).astype(np.float32)
        s.Static = st
        cm_ = cmeta.set_index('country').loc[cs][['trade_dependency_score', 'port_capacity_index', 'logistics_performance_index']]
        s.meta = ((cm_ - cm_.mean()) / cm_.std()).values.astype(np.float32)
        M = np.zeros((s.C, s.R), np.float32)
        M[s.o, np.arange(s.R)] = 1
        M[s.d, np.arange(s.R)] = 1
        s.Mn = M / M.sum(1, keepdims=True)
        A = np.zeros((s.C, s.C), np.float32)
        for a, b in zip(s.o, s.d):
            A[a, b] += 1
            A[b, a] += 1
        A = A + np.eye(s.C, dtype=np.float32)
        s.A = A / A.sum(1, keepdims=True)
        s.n_edges = int((A - np.eye(s.C) > 0).sum() // 2)
        ww, rr = np.meshgrid(np.arange(K - 1, s.W), np.arange(s.R), indexing='ij')
        s.sw = ww.ravel()
        s.sr = rr.ravel()
        s.y_reg = s.delay[s.sw, s.sr]
        s.y_clf = (s.status[s.sw, s.sr] == 'Disrupted').astype(np.float32)
        s.build(s.Dyn)

    def build(s, Dyn):
        s.cur = Dyn
        offs = np.arange(-(K - 1), 1)
        s.SEQ = Dyn[s.sw[:, None] + offs, s.sr[:, None]].astype(np.float32)
        s.X = np.concatenate([Dyn[s.sw, s.sr], s.Static[s.sr]], 1).astype(np.float32)
        Nd = np.einsum('cr,wrf->wcf', s.Mn, Dyn)
        Nf = np.concatenate([Nd, np.broadcast_to(s.meta, (s.W, s.C, 3))], 2).astype(np.float32)
        s.NODE_W = Nf

    def perturbed(s, kind, level, seed, test_start):
        rng = np.random.default_rng(seed)
        Dp = s.Dyn.copy()
        lo = max(0, test_start - K)
        blk = Dp[lo:]
        if kind == 'noise':
            blk += rng.normal(0, level, blk.shape).astype(np.float32)
        elif kind == 'missing':
            blk[rng.random(blk.shape) < level] = 0.0
        Dp[lo:] = np.clip(blk, s.zmin, s.zmax)
        return Dp


class Net(nn.Module):

    def __init__(s, g, t, raw, A, o, d, dnode=None, dseq=None, draw=None, h=64, drop=0.3):
        dnode = dnode or len(DYN) + 3
        dseq = dseq or len(DYN)
        draw = draw or len(DYN) + 6
        super().__init__()
        s.g, s.t, s.raw = (g, t, raw)
        s.register_buffer('A', torch.tensor(A))
        s.register_buffer('o', torch.tensor(o))
        s.register_buffer('d', torch.tensor(d))
        if g:
            s.g1 = nn.Linear(2 * dnode, h)
            s.g2 = nn.Linear(2 * h, h)
        if t:
            s.gru = nn.GRU(dseq, h, batch_first=True)
        din = (2 * h if g else 0) + (h if t else 0) + (draw if raw else 0)
        s.head = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(s, seq, x, nodes, r):
        parts = []
        if s.g:
            h = torch.relu(s.g1(torch.cat([nodes, torch.matmul(s.A, nodes)], -1)))
            h = torch.relu(s.g2(torch.cat([h, torch.matmul(s.A, h)], -1)))
            i = torch.arange(len(r))
            parts.append(torch.cat([h[i, s.o[r]], h[i, s.d[r]]], -1))
        if s.t:
            parts.append(s.gru(seq)[1][-1])
        if s.raw:
            parts.append(x)
        return s.head(torch.cat(parts, -1)).squeeze(-1)
VARIANTS = {'full': (1, 1, 1), 'no_graph': (0, 1, 1), 'no_temporal': (1, 0, 1), 'no_fusion': (1, 1, 0), 'mlp': (0, 0, 1)}


def batch(D, idx):
    return (torch.tensor(D.SEQ[idx]), torch.tensor(D.X[idx]), torch.tensor(D.NODE_W[D.sw[idx]]), torch.tensor(D.sr[idx]))


def predict(model, D, idx, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            out.append(model(*batch(D, idx[i:i + bs])).numpy())
    return np.concatenate(out)


def reg_metrics(y, p):
    return dict(MAE=float(mean_absolute_error(y, p)), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=float(r2_score(y, p)))


def best_thr(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-09)
    return float(t[np.argmax(f[:-1])])


def clf_metrics(y, s, thr):
    yh = (s >= thr).astype(int)
    return dict(PRAUC=float(average_precision_score(y, s)), ROCAUC=float(roc_auc_score(y, s)), F1=float(f1_score(y, yh)), Precision=float(precision_score(y, yh, zero_division=0)), Recall=float(recall_score(y, yh)), Accuracy=float(accuracy_score(y, yh)), MCC=float(matthews_corrcoef(y, yh)))


def split_idx(D, tr_rng, va_rng, te_rng):
    f = lambda a, b: np.where((D.sw >= a) & (D.sw < b))[0]
    return (f(*tr_rng), f(*va_rng), f(*te_rng))
os.makedirs('results', exist_ok=True)
