import json, glob, os, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
R = 'results/'
OUTF = 'results/figures/'
os.makedirs(OUTF, exist_ok=True)
TEX = 'results/tables/'
os.makedirs(TEX, exist_ok=True)


def rd(f):
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
nn = rd(R + 'nn_main_pre.jsonl')
sk = rd(R + 'sk_main_pre.jsonl')
nne = rd(R + 'nn_early_pre.jsonl')
ske = rd(R + 'sk_early_pre.jsonl')
nn9 = rd(R + 'nn_main_all9.jsonl')
sk9 = rd(R + 'sk_main_all9.jsonl')
NAME = {'mean': 'Training-set baseline', 'linear': 'Linear / Logistic Regression', 'rf': 'Random Forest', 'xgb': 'XGBoost', 'mlp': 'MLP (static features)', 'no_graph': 'GRU + features (no graph)', 'no_temporal': 'GNN + features (no temporal)', 'no_fusion': 'GNN + GRU (no raw-feature fusion)', 'full': 'PharmaChain-Guard (full)'}
MAIN = ['mean', 'linear', 'rf', 'xgb', 'mlp', 'no_graph', 'no_temporal', 'full']


def get(recs, task, variant, key='test'):
    return [r for r in recs if r['task'] == task and r['variant'] == variant]


def ms(recs, task, variant, metric, section='test', sub=None):
    rs = get(recs, task, variant)
    if not rs:
        return None
    v = [r[section][sub][metric] if sub else r[section][metric] for r in rs if sub is None or sub in r.get('robust', {}) or section != 'robust']
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v))
allr = nn + sk


def fmt(t, d=3, bold=False, sd=True):
    if t is None:
        return '--'
    m, s, n = t
    x = f'{m:.{d}f}' + (f'$\\pm${s:.{d}f}' if n > 1 and sd else '')
    return f'\\textbf{{{x}}}' if bold else x


def best_of(rows, col, lower):
    vals = {k: v[col][0] for k, v in rows.items() if v[col] is not None and k != 'mean'}
    return (min if lower else max)(vals, key=vals.get)


def table(task, cols, lowers, caption, label, path, variants=MAIN, d=3):
    rows = {}
    for v in variants:
        rows[v] = {c: ms(allr, task, v, c) for c in cols}
    best = {c: best_of(rows, c, lw) for c, lw in zip(cols, lowers)}
    heads = {'MAE': 'MAE (days)', 'RMSE': 'RMSE (days)', 'R2': '$R^2$', 'PRAUC': 'PR-AUC', 'ROCAUC': 'ROC-AUC', 'F1': 'F1', 'Precision': 'Precision', 'Recall': 'Recall', 'MCC': 'MCC', 'Accuracy': 'Accuracy'}
    s = '\\begin{table}[H]\n\\centering\n' + ('\\footnotesize' if len(cols) > 3 else '\\small') + '\n\\caption{' + caption + '}\n\\label{' + label + '}\n\\begin{tabularx}{\\textwidth}{l' + 'C' * len(cols) + '}\n\\toprule\n\\textbf{Model} & ' + ' & '.join(('\\textbf{' + heads[c] + '}' for c in cols)) + ' \\\\\n\\midrule\n'
    for v in variants:
        nm = NAME[v]
        nm = '\\textbf{' + nm + '}' if v == 'full' else nm
        s += nm + ' & ' + ' & '.join((fmt(rows[v][c], d, bold=best[c] == v) for c in cols)) + ' \\\\\n'
        if v == 'mean':
            s += '\\midrule\n'
    s += '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
    open(TEX + path, 'w').write(s)
    return rows
reg_rows = table('reg', ['MAE', 'RMSE', 'R2'], [1, 1, 0], 'Continuous delay prediction on the chronological test set (mean $\\pm$ standard deviation over 5 seeds for stochastic models; best value among trained models in bold).', 'tab:reg', 'reg.tex')
clf_rows = table('clf', ['PRAUC', 'ROCAUC', 'F1', 'Precision', 'Recall', 'MCC'], [0] * 6, 'Severe-disruption classification (delay $>$ 12 days) on the chronological test set. The test-set prevalence of the positive class is 7.4\\%. Threshold chosen on the validation set (maximum F1).', 'tab:clf', 'clf.tex')


def pval(task, metric, a, b):
    x = [r['test'][metric] for r in get(allr, task, a)]
    y = [r['test'][metric] for r in get(allr, task, b)]
    return stats.ttest_ind(x, y, equal_var=False).pvalue if len(x) > 1 and len(y) > 1 else float('nan')
ab = ['full', 'no_graph', 'no_temporal', 'no_fusion']
s = '\\begin{table}[H]\n\\centering\n\\small\n\\caption{Ablation of the analytical modules (test set, mean $\\pm$ s.d.\\ over 5 seeds). $p$-values are Welch $t$-tests of each variant against the full model; the blockchain layer does not affect predictions and is evaluated separately.}\n\\label{tab:ablation}\n\\begin{tabularx}{\\textwidth}{p{3.4cm}CCCCC}\n\\toprule\n\\textbf{Configuration} & \\textbf{MAE (days)} & \\textbf{$R^2$} & \\textbf{$p$ ($R^2$)} & \\textbf{PR-AUC} & \\textbf{$p$ (PR-AUC)} \\\\\n\\midrule\n'
for v in ab:
    pr = pval('reg', 'R2', 'full', v) if v != 'full' else None
    pc = pval('clf', 'PRAUC', 'full', v) if v != 'full' else None
    s += ('\\textbf{Full PharmaChain-Guard}' if v == 'full' else {'no_graph': 'Without graph learning', 'no_temporal': 'Without temporal encoder', 'no_fusion': 'Without raw-feature fusion'}[v]) + ' & ' + fmt(ms(allr, 'reg', v, 'MAE')) + ' & ' + fmt(ms(allr, 'reg', v, 'R2')) + ' & ' + ('--' if pr is None else f'{pr:.3f}') + ' & ' + fmt(ms(allr, 'clf', v, 'PRAUC')) + ' & ' + ('--' if pc is None else f'{pc:.3f}') + ' \\\\\n'
s += '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(TEX + 'ablation.tex', 'w').write(s)
conds = [('clean', None), ('noise0.25', 'Noise $\\sigma=0.25$'), ('noise0.5', 'Noise $\\sigma=0.50$'), ('missing0.15', '15\\% missing'), ('missing0.3', '30\\% missing')]
RV = ['linear', 'xgb', 'no_graph', 'full']


def rob(recs, task, v, cond, metric):
    rs = get(recs, task, v)
    if not rs:
        return None
    x = [r['test'][metric] if cond == 'clean' else r['robust'][cond][metric] for r in rs]
    return (np.mean(x), np.std(x, ddof=1) if len(x) > 1 else 0, len(x))
early = nne + ske
s = "\\begin{table}[H]\n\\centering\n\\small\n\\caption{Robustness of the test-set results. Perturbations are applied to the test windows: noise is Gaussian with a standard deviation equal to the stated fraction of each feature's training standard deviation, and missing values are replaced by the training mean. The last column retrains each model on an older window only (weeks 10--250) and evaluates on the same test period.}\n\\label{tab:robust}\n\\begin{tabularx}{\\textwidth}{llCCCCCC}\n\\toprule\n\\textbf{Metric} & \\textbf{Model} & \\textbf{Clean} & \\textbf{Noise 0.25} & \\textbf{Noise 0.50} & \\textbf{15\\% miss.} & \\textbf{30\\% miss.} & \\textbf{Older window} \\\\\n\\midrule\n"
first = True
for task, metric, lab in [('reg', 'R2', '$R^2$ (delay)'), ('clf', 'PRAUC', 'PR-AUC (severe)')]:
    if not first:
        s += '\\midrule\n'
    first = False
    for i, v in enumerate(RV):
        vals = [fmt(rob(allr, task, v, c, metric), 3, sd=False) for c, _ in conds]
        e = get(early, task, v)
        ev = fmt((np.mean([r['test'][metric] for r in e]), 0, len(e)), 3, sd=False) if e else '--'
        nm = {'linear': 'Linear / Logistic', 'xgb': 'XGBoost', 'no_graph': 'GRU + features', 'full': 'PharmaChain-Guard'}[v]
        s += (lab if i == 0 else '') + ' & ' + nm + ' & ' + ' & '.join(vals) + ' & ' + ev + ' \\\\\n'
s += '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(TEX + 'robust.tex', 'w').write(s)
s = '\\begin{table}[H]\n\\centering\n\\small\n\\caption{Measured computational cost on a single CPU core (no GPU). Inference time is per sample over a batch of 2048 test samples; training time is the mean wall-clock time per run (neural models include early stopping). Size is $4\\times$ parameters for neural models and the serialized size for the others.}\n\\label{tab:eff}\n\\begin{tabularx}{\\textwidth}{lCCCC}\n\\toprule\n\\textbf{Model (delay task)} & \\textbf{Parameters} & \\textbf{Size (MB)} & \\textbf{Inference (ms/sample)} & \\textbf{Train time (s)} \\\\\n\\midrule\n'
for v in ['linear', 'rf', 'xgb', 'mlp', 'no_graph', 'no_temporal', 'full']:
    rs = get(allr, 'reg', v)
    if not rs:
        continue
    p = rs[0].get('params') or (13 if v == 'linear' else None)
    size = p * 4 / 1000000.0 if p else np.mean([r['size_mb'] for r in rs if 'size_mb' in r])
    inf = np.mean([r['infer_ms'] for r in rs if 'infer_ms' in r])
    tt = np.mean([r['train_sec'] for r in rs])
    s += NAME[v] + ' & ' + (f'{p:,}'.replace(',', '{,}') if p else '--') + f' & {size:.2f} & {inf:.4f} & {tt:.1f} \\\\\n'
s += '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(TEX + 'eff.tex', 'w').write(s)
a9 = nn9 + sk9
s = '\\begin{table}[H]\n\\centering\n\\small\n\\caption{Effect of including post-outcome or redundant inputs (all nine operational variables, including freight cost, container availability and carbon emissions) on the test set.}\n\\label{tab:leak}\n\\begin{tabularx}{\\textwidth}{lCCC}\n\\toprule\n\\textbf{Model} & \\textbf{Test $R^2$ (all nine inputs)} & \\textbf{Test $R^2$ (selected inputs)} & \\textbf{Test PR-AUC (all nine inputs)} \\\\\n\\midrule\n'
for v in ['linear', 'xgb', 'rf', 'mlp', 'full']:
    if not get(a9, 'reg', v):
        continue
    s += NAME[v] + ' & ' + fmt(ms(a9, 'reg', v, 'R2')) + ' & ' + fmt(ms(allr, 'reg', v, 'R2')) + ' & ' + fmt(ms(a9, 'clf', v, 'PRAUC')) + ' \\\\\n'
s += '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(TEX + 'leak.tex', 'w').write(s)
summ = {'reg': {v: {m: ms(allr, 'reg', v, m) for m in ['MAE', 'RMSE', 'R2']} for v in MAIN}, 'clf': {v: {m: ms(allr, 'clf', v, m) for m in ['PRAUC', 'ROCAUC', 'F1', 'Precision', 'Recall', 'MCC', 'Accuracy']} for v in MAIN}}
json.dump(summ, open(R + 'summary.json', 'w'), indent=1, default=float)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
full0 = [r for r in nn if r['task'] == 'reg' and r['variant'] == 'full' and (r['seed'] == 0)]
if full0:
    h = np.array(full0[0]['hist'])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(range(1, len(h) + 1), h[:, 0], label='Training loss', color='#c0392b')
    ax.plot(range(1, len(h) + 1), h[:, 1], label='Validation loss', color='#1f4e9c')
    ax.axvline(full0[0]['best_epoch'], ls='--', color='gray', lw=1, label=f"Selected epoch ({full0[0]['best_epoch']})")
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Mean squared error (standardized delay)')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTF + 'loss_curve.png', dpi=300)
    plt.close()
if os.path.exists(R + 'preds_reg.npz'):
    z = np.load(R + 'preds_reg.npz')
    rng = np.random.default_rng(0)
    i = rng.choice(len(z['y']), 1500, replace=False)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.scatter(z['y'][i], z['p'][i], s=6, alpha=0.45, color='#1f4e9c')
    lim = [0, max(z['y'].max(), z['p'].max())]
    ax.plot(lim, lim, 'k--', lw=1)
    r2 = 1 - ((z['y'] - z['p']) ** 2).sum() / ((z['y'] - z['y'].mean()) ** 2).sum()
    ax.set_xlabel('Observed shipping delay (days)')
    ax.set_ylabel('Predicted shipping delay (days)')
    ax.text(0.04, 0.93, f"$R^2$ = {r2:.3f} (all {len(z['y']):,} test samples)", transform=ax.transAxes, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTF + 'pred_vs_obs.png', dpi=300)
    plt.close()
lab = {'trade_volume_tonnes': 'Trade volume', 'port_congestion_index': 'Port congestion', 'fuel_cost_index': 'Fuel cost index', 'commodity_price_index': 'Commodity price index', 'weather_disruption_score': 'Weather disruption', 'geopolitical_risk_score': 'Geopolitical risk'}
pr = [r for r in nn if r['variant'] == 'full' and r['seed'] == 0 and ('perm_importance' in r)]
if len(pr) == 2:
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, task, title, xl in [(axs[0], 'reg', 'Delay regression', 'Increase in MAE (days)'), (axs[1], 'clf', 'Severe-disruption classification', 'Decrease in PR-AUC')]:
        r = [x for x in pr if x['task'] == task][0]['perm_importance']
        items = sorted(r.items(), key=lambda kv: kv[1] if task == 'reg' else -kv[1])
        ax.barh([lab[k] for k, _ in items], [v if task == 'reg' else -v for _, v in items], color='#1f4e9c')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xl)
    fig.tight_layout()
    fig.savefig(OUTF + 'perm_importance.png', dpi=300)
    plt.close()
g = pd.read_csv(R + 'route_stress.csv').head(10)
fig, ax = plt.subplots(figsize=(6, 3.8))
y = np.arange(len(g))[::-1]
ax.hlines(y, 49, g.S, color='#9bb7e0')
ax.plot(g.S, y, 'o', color='#1f4e9c')
ax.set_yticks(y)
ISO = dict(pd.read_csv(os.environ.get('SCM_DATA', './dataset/') + 'country_metadata.csv')[['country', 'iso3']].values)
ax.set_yticklabels([f'{r.route_id} ({ISO[r.origin_country]}–{ISO[r.destination_country]})' for r in g.itertuples()], fontsize=9)
ax.set_xlim(49, 52)
ax.set_xlabel('Mean composite stress score')
fig.tight_layout()
fig.savefig(OUTF + 'route_stress.png', dpi=300)
plt.close()
print('aggregate done; rows: nn', len(nn), 'sk', len(sk), 'nn_early', len(nne), 'sk_early', len(ske), 'nn9', len(nn9), 'sk9', len(sk9))
c = json.load(open(R + 'chain.json'))
t = '\\begin{table}[H]\n\\centering\n\\caption{Measured behavior of the local SHA-256 hash-chain evidence layer on the 31,300 operational records (single process, single CPU core; hash computation only, excluding network, consensus and signature costs).}\n\\label{tab:chain}\n\\begin{tabularx}{\\textwidth}{lX}\n\\toprule\n\\textbf{Metric} & \\textbf{Measured value} \\\\\n\\midrule\n'
rows = [('Records committed', f"{c['n_records']:,}".replace(',', '{,}')), ('Commit time, whole chain (s)', f"{c['commit_total_s']:.3f}"), ('Commit rate (records/s)', f"{c['commit_records_per_s']:,.0f}".replace(',', '{,}')), ('Verification time, whole chain (s)', f"{c['verify_total_s']:.3f}"), ('Verification rate (records/s)', f"{c['verify_records_per_s']:,.0f}".replace(',', '{,}')), ('Single-record check (\\textmu s)', f"{c['single_record_check_us']:.1f}"), ('False alerts on the untampered chain', str(c['false_alerts_on_untampered'])), ('Tampered records detected', f"{c['tamper_detected']} of {c['tamper_trials']}"), ('Tampered records located at the exact index', f"{c['tamper_localised_exactly']} of {c['tamper_trials']}")]
for a, b in rows:
    t += a + ' & ' + b + ' \\\\\n'
t += '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(TEX + 'chain.tex', 'w').write(t)
