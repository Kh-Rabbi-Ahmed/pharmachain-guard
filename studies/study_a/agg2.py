import json
T = 'results/tables/'
ce = json.load(open('results/calib_eval.json'))
v = json.load(open('results/vsr.json'))
pc = lambda x: f'{100 * x:.1f}'
rows = ''
for name in ['Linear regression', 'XGBoost', 'PharmaChain-Guard (full)']:
    a = ce['interval'][f'{name}|0.1']
    b = ce['interval'][f'{name}|0.2']
    nm = '\\textbf{' + name + '}' if 'full' in name else name
    rows += f"{nm} & {pc(a['static_cov'])} & {pc(a['roll_cov'])} & {a['static_w']:.2f} / {a['roll_w']:.2f} & {pc(b['static_cov'])} & {pc(b['roll_cov'])} \\\\\n"
t = '\\begin{table}[H]\n\\centering\n\\small\n\\caption{Test-set coverage (\\%) of conformal prediction intervals for the delay. Static: calibrated once on the validation residuals. Rolling: recalibrated each week on the residuals of the preceding 26 weeks. The width is the mean interval width in days (nominal 90\\% level). Values for the full model are means over five seeds.}\n\\label{tab:interval}\n\\begin{tabularx}{\\textwidth}{lCCCCC}\n\\toprule\n\\textbf{Model} & \\textbf{90\\% static} & \\textbf{90\\% rolling} & \\textbf{Width 90\\% (static / rolling)} & \\textbf{80\\% static} & \\textbf{80\\% rolling} \\\\\n\\midrule\n' + rows + '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(T + 'interval.tex', 'w').write(t)
lab = {'raw': 'Raw score', 'platt': 'Static Platt scaling', 'rollplatt': 'Rolling Platt scaling', 'rollgauss': 'Rolling regression-based'}
rows = ''
for name in ['Logistic regression', 'XGBoost', 'PharmaChain-Guard (full)']:
    for i, m in enumerate(['raw', 'platt', 'rollplatt', 'rollgauss']):
        r = ce['prob'][name][m]
        nm = name if i == 0 else ''
        if 'full' in name and i == 0:
            nm = '\\textbf{' + name + '}'
        rows += f"{nm} & {lab[m]} & {r['Brier']:.3f} & {r['ECE']:.3f} & {r['LogLoss']:.3f} & {100 * r['MeanPred']:.1f} & {r['PRAUC']:.3f} \\\\\n"
    rows += '\\midrule\n' if name != 'PharmaChain-Guard (full)' else ''
t = '\\begin{table}[H]\n\\centering\n\\small\n\\caption{Probability quality for severe disruption on the test set (observed prevalence 7.4\\%). ECE is the expected calibration error with ten equal-count bins. Mean predicted is the average predicted probability in \\%. Raw scores come from the class-weighted models and are not probabilities. Static Platt scaling is fitted once on the validation set. Rolling methods are refitted each week on the preceding 26 weeks. The regression-based probability is $1-\\Phi((12-\\hat{s})/\\hat{\\sigma})$ from the delay model. Values for the full model are means over five seeds.}\n\\label{tab:prob}\n\\begin{tabularx}{\\textwidth}{llCCCCC}\n\\toprule\n\\textbf{Model} & \\textbf{Method} & \\textbf{Brier} & \\textbf{ECE} & \\textbf{Log loss} & \\textbf{Mean pred.\\ (\\%)} & \\textbf{PR-AUC} \\\\\n\\midrule\n' + rows + '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(T + 'prob.tex', 'w').write(t)
S = v['tests']
n1 = 300


def f(x, n):
    return f'{x} / {n}'
tam = [('Alter a stored score (chain not repaired)', S['S1_alter_score'], 300), ('Alter a stored score and recompute the chain', S['S2_alter_score_and_recompute_chain'], 300), ('Poison a source input value', S['S3_poison_input'], 300), ('Modify one model weight', S['S4_modify_model'], S['S4_trials'])]
rows = ''.join((f'{a} & {f(c[0], n)} & {f(c[1], n)} & {f(c[2], n)} \\\\\n' for a, c, n in tam))
t = '\\begin{table}[H]\n\\centering\n\\small\n\\caption{Detection of tampering with the scoring audit trail (detected / trials). The untampered trail produced no alert in any check. Chain: hash-chain verification only. Anchored: chain verification against a head digest stored in an independent location. Replay: auditor recomputes the input digest, model digest, and prediction.}\n\\label{tab:tamper}\n\\begin{tabularx}{\\textwidth}{lCCC}\n\\toprule\n\\textbf{Scenario} & \\textbf{Chain only} & \\textbf{Chain + anchored head} & \\textbf{Replay audit} \\\\\n\\midrule\n' + rows + '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(T + 'tamper.tex', 'w').write(t)
rows = [('Scoring records committed', f"{v['n']:,}".replace(',', '{,}')), ('Record size (bytes)', str(v['record_bytes'])), ('Model inference (\\textmu s per sample)', f"{v['infer_us_per_sample']:.1f}"), ('Record construction incl.\\ input digest (\\textmu s)', f"{v['record_build_us']:.1f}"), ('Chain commit (\\textmu s per record)', f"{v['commit_us']:.1f}"), ('Chain verification (\\textmu s per record)', f"{v['chain_verify_us']:.1f}"), ('Replay audit (\\textmu s per record)', f"{v['replay_us']:.1f}")]
t = '\\begin{table}[H]\n\\centering\n\\small\n\\caption{Measured cost of verifiable scoring on a single CPU core (4,700 test-period predictions of the full model; model inference is timed on a batch of 256).}\n\\label{tab:vsr}\n\\begin{tabularx}{\\textwidth}{lC}\n\\toprule\n\\textbf{Quantity} & \\textbf{Measured value} \\\\\n\\midrule\n' + ''.join((f'{a} & {b} \\\\\n' for a, b in rows)) + '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'
open(T + 'vsr.tex', 'w').write(t)
print('ok')
