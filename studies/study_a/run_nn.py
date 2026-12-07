import sys
sys.path.insert(0, '.')
from lib import *
import copy
mode = sys.argv[1]
seeds = [int(x) for x in sys.argv[2].split(',')]
tasks = sys.argv[3].split(',')
variants = sys.argv[4].split(',')
FS = os.environ.get('FEATSET', 'pre')
OUT = f'results/nn_{mode}_{FS}.jsonl'
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        j = json.loads(l)
        done.add((j['task'], j['variant'], j['seed']))
if mode == 'main':
    TR, VA, TE, TE0 = ((K - 1, 438), (438, 532), (532, 626), 532)
    TRAIN_END = 438
else:
    TR, VA, TE, TE0 = ((K - 1, 250), (250, 340), (532, 626), 532)
    TRAIN_END = 250
D = Data(TRAIN_END)
tr, va, te = split_idx(D, TR, VA, TE)
MAXEP, PAT, BS = (60, 8, 256)


def tgt(task):
    if task == 'reg':
        m, s = (D.y_reg[tr].mean(), D.y_reg[tr].std())
        return ((D.y_reg - m) / s, m, s)
    return (D.y_clf, 0, 1)


def evaluate(task, model, Dd, idx, m, s, thr=None, y=None):
    p = predict(model, Dd, idx)
    if task == 'reg':
        return (reg_metrics(D.y_reg[idx], p * s + m), p)
    sc = 1 / (1 + np.exp(-p))
    return (clf_metrics(D.y_clf[idx], sc, thr) if thr is not None else None, sc)
for task in tasks:
    for variant in variants:
        for seed in seeds:
            if (task, variant, seed) in done:
                continue
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Net(*VARIANTS[variant], D.A, D.o, D.d)
            opt = torch.optim.Adam(model.parameters(), 0.001)
            y, m, s = tgt(task)
            yt = torch.tensor(y.astype(np.float32))
            pw = None
            if task == 'clf':
                pw = torch.tensor((1 - D.y_clf[tr].mean()) / D.y_clf[tr].mean())
            lossf = (lambda o, t: ((o - t) ** 2).mean()) if task == 'reg' else lambda o, t: nn.functional.binary_cross_entropy_with_logits(o, t, pos_weight=pw)
            best, bstate, bad, hist = (1000000000.0, None, 0, [])
            t0 = time.time()
            for ep in range(MAXEP):
                model.train()
                perm = rng.permutation(tr)
                tl = 0
                for i in range(0, len(perm), BS):
                    b = perm[i:i + BS]
                    opt.zero_grad()
                    l = lossf(model(*batch(D, b)), yt[b])
                    l.backward()
                    opt.step()
                    tl += l.item() * len(b)
                tl /= len(perm)
                model.eval()
                with torch.no_grad():
                    vl = float(np.mean([lossf(model(*batch(D, va[i:i + 2048])), yt[va[i:i + 2048]]).item() * len(va[i:i + 2048]) for i in range(0, len(va), 2048)]) * 0 + sum((lossf(model(*batch(D, va[i:i + 2048])), yt[va[i:i + 2048]]).item() * len(va[i:i + 2048]) for i in range(0, len(va), 2048))) / len(va))
                hist.append((tl, vl))
                if vl < best - 1e-05:
                    best, bstate, bad = (vl, copy.deepcopy(model.state_dict()), 0)
                else:
                    bad += 1
                    if bad >= PAT:
                        break
            model.load_state_dict(bstate)
            ttrain = time.time() - t0
            rec = dict(task=task, variant=variant, seed=seed, mode=mode, epochs=len(hist), best_epoch=int(np.argmin([h[1] for h in hist])) + 1, train_sec=ttrain, params=int(sum((p.numel() for p in model.parameters()))))
            thr = None
            if task == 'clf':
                _, sv = evaluate(task, model, D, va, m, s)
                thr = best_thr(D.y_clf[va], sv)
                rec['thr'] = thr
            rec['test'], pt = evaluate(task, model, D, te, m, s, thr)
            if mode == 'main' and FS != 'all9':
                t1 = time.time()
                predict(model, D, te[:2048])
                rec['infer_ms'] = (time.time() - t1) / min(2048, len(te)) * 1000
                rob = {}
                for kind, lv in [('noise', 0.25), ('noise', 0.5), ('missing', 0.15), ('missing', 0.3)]:
                    acc = []
                    for rep in range(3):
                        Dp = copy.copy(D)
                        Dp.build(D.perturbed(kind, lv, 100 + rep, TE0))
                        r_, _ = evaluate(task, model, Dp, te, m, s, thr)
                        acc.append(r_)
                    rob[f'{kind}{lv}'] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
                rec['robust'] = rob
                if seed == 0 and variant == 'full':
                    rec['hist'] = hist
                    np.savez(f'results/preds_{task}.npz', y=(D.y_reg if task == 'reg' else D.y_clf)[te], p=pt * s + m if task == 'reg' else pt, w=D.sw[te], r=D.sr[te])
                    base = rec['test']
                    imp = {}
                    for fi, fn in enumerate(DYN):
                        ds = []
                        for rep in range(3):
                            r2 = np.random.default_rng(200 + rep)
                            Dq = D.Dyn.copy()
                            lo = TE0 - K
                            blk = Dq[lo:, :, fi].copy()
                            fl = blk.ravel()
                            r2.shuffle(fl)
                            Dq[lo:, :, fi] = fl.reshape(blk.shape)
                            Dp = copy.copy(D)
                            Dp.build(Dq)
                            r_, _ = evaluate(task, model, Dp, te, m, s, thr)
                            ds.append(r_)
                        key = 'MAE' if task == 'reg' else 'PRAUC'
                        imp[fn] = float(np.mean([d[key] for d in ds]) - base[key])
                    rec['perm_importance'] = imp
            with open(OUT, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(mode, task, variant, seed, rec['epochs'], round(ttrain, 1), rec['test'], flush=True)
