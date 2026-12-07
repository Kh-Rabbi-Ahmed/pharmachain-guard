import sys
sys.path.insert(0, '.')
from lib import *
import copy, hashlib, json, random
from scipy.stats import norm
D_ = Data(438)
tr, va, te = split_idx(D_, (K - 1, 438), (438, 532), (532, D_.W))
MAXEP, PAT, BS = (60, 8, 256)
torch.manual_seed(0)
rng = np.random.default_rng(0)
m_, s_ = (D_.y_reg[tr].mean(), D_.y_reg[tr].std())
y = torch.tensor(((D_.y_reg - m_) / s_).astype(np.float32))
model = Net(1, 1, 1, D_.A, D_.o, D_.d)
opt = torch.optim.Adam(model.parameters(), 0.001)
best, bs, bad = (1000000000.0, None, 0)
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
    if vl < best - 1e-05:
        best, bs, bad = (vl, copy.deepcopy(model.state_dict()), 0)
    else:
        bad += 1
        if bad >= PAT:
            break
model.load_state_dict(bs)
model.eval()
pv = predict(model, D_, va) * s_ + m_
pt = predict(model, D_, te) * s_ + m_
res = np.abs(D_.y_reg[va] - pv)
q = np.quantile(res, min(1, 0.9 * (1 + 1 / len(res))), method='higher')
q = float(q)
sd = float(np.std(D_.y_reg[va] - pv))


def model_digest(mdl):
    h = hashlib.sha256()
    for k in sorted(mdl.state_dict()):
        h.update(k.encode())
        h.update(mdl.state_dict()[k].detach().numpy().tobytes())
    return h.hexdigest()


def input_digest(Dd, i):
    h = hashlib.sha256()
    h.update(Dd.SEQ[i].tobytes())
    h.update(Dd.X[i].tobytes())
    h.update(Dd.NODE_W[Dd.sw[i]].tobytes())
    h.update(np.int64(Dd.sr[i]).tobytes())
    return h.hexdigest()
canon = lambda r: json.dumps(r, sort_keys=True, separators=(',', ':')).encode()
MD = model_digest(model)
N = len(te)
H0 = b'\x00' * 32
t0 = time.perf_counter()
recs = []
for j, i in enumerate(te):
    p = float(pt[j])
    recs.append(dict(route=int(D_.sr[i]), week=int(D_.sw[i]), input_sha=input_digest(D_, i), pred=round(p, 6), lo=round(p - q, 6), hi=round(p + q, 6), p_severe=round(float(1 - norm.cdf((12 - p) / sd)), 6), model_sha=MD))
t_build = time.perf_counter() - t0


def commit(recs):
    digs = []
    prev = H0
    for r in recs:
        prev = hashlib.sha256(canon(r) + prev).digest()
        digs.append(prev)
    return digs


def chain_verify(recs, digs, head=None):
    prev = H0
    for i, r in enumerate(recs):
        if hashlib.sha256(canon(r) + prev).digest() != digs[i]:
            return i
        prev = digs[i]
    if head is not None and digs[-1] != head:
        return len(recs) - 1
    return -1
t0 = time.perf_counter()
digs = commit(recs)
t_commit = time.perf_counter() - t0
head = digs[-1]


def replay(recs, Dd, mdl, idxs, tol=0.0001):
    md = model_digest(mdl)
    if any((r['model_sha'] != md for r in recs[:1])):
        return 0
    p = predict(mdl, Dd, idxs) * s_ + m_
    for j, i in enumerate(idxs):
        r = recs[j]
        if input_digest(Dd, i) != r['input_sha'] or abs(float(p[j]) - r['pred']) > tol or r['model_sha'] != md:
            return j
    return -1
t0 = time.perf_counter()
bad = replay(recs, D_, model, te)
t_replay = time.perf_counter() - t0
t0 = time.perf_counter()
bad2 = chain_verify(recs, digs, head)
t_cv = time.perf_counter() - t0
R = dict(n=N, model_params=int(sum((p.numel() for p in model.parameters()))), record_build_us=t_build / N * 1000000.0, commit_us=t_commit / N * 1000000.0, chain_verify_us=t_cv / N * 1000000.0, replay_us=t_replay / N * 1000000.0, replay_false_alerts=int(bad != -1), chain_false_alerts=int(bad2 != -1), record_bytes=int(np.mean([len(canon(r)) for r in recs])))
t0 = time.perf_counter()
predict(model, D_, te[:256])
R['infer_us_per_sample'] = (time.perf_counter() - t0) / 256 * 1000000.0
random.seed(0)
T = 300
res = {}


def det(mod_recs, mod_digs, Dd, mdl, k=None):
    c = chain_verify(mod_recs, mod_digs, None) != -1
    ca = chain_verify(mod_recs, mod_digs, head) != -1
    rp = replay(mod_recs, Dd, mdl, te) != -1
    return (c, ca, rp)


def tally(rows):
    return [int(sum((r[i] for r in rows))) for i in range(3)]
rows = []
for _ in range(T):
    k = random.randrange(N)
    mod = [dict(r) for r in recs]
    mod[k]['pred'] = round(mod[k]['pred'] + random.choice([-1, 1]) * random.uniform(0.01, 3), 6)
    rows.append(det(mod, digs, D_, model))
res['S1_alter_score'] = tally(rows)
rows = []
for _ in range(T):
    k = random.randrange(N)
    mod = [dict(r) for r in recs]
    mod[k]['pred'] = round(mod[k]['pred'] + random.choice([-1, 1]) * random.uniform(0.01, 3), 6)
    rows.append(det(mod, commit(mod), D_, model))
res['S2_alter_score_and_recompute_chain'] = tally(rows)
rows = []
for _ in range(T):
    k = random.randrange(N)
    Dp = copy.copy(D_)
    Dp.SEQ = D_.SEQ.copy()
    Dp.SEQ[te[k], -1, random.randrange(D_.SEQ.shape[2])] += random.uniform(0.05, 2)
    c = chain_verify(recs, digs, None) != -1
    ca = chain_verify(recs, digs, head) != -1
    rp = input_digest(Dp, te[k]) != recs[k]['input_sha']
    rows.append((c, ca, rp))
res['S3_poison_input'] = tally(rows)
rows = []
for _ in range(50):
    m2 = copy.deepcopy(model)
    ps = list(m2.parameters())
    pp = ps[random.randrange(len(ps))]
    with torch.no_grad():
        pp.view(-1)[random.randrange(pp.numel())] += random.uniform(0.001, 0.1)
    rows.append((chain_verify(recs, digs, None) != -1, chain_verify(recs, digs, head) != -1, replay(recs[:300], D_, m2, te[:300]) != -1))
res['S4_modify_model'] = tally(rows)
res['S4_trials'] = 50
res['trials_per_test'] = T
R['tests'] = res
R['calibration_q_days'] = float(q)
json.dump(R, open('results/vsr.json', 'w'), indent=1)
print(json.dumps(R, indent=1))
