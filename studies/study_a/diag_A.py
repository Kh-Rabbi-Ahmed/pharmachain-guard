import sys, os, json
sys.path.insert(0, '.')
from lib import *
from scipy import stats as st
from sklearn.linear_model import LinearRegression
D_ = Data(438)
tr, va, te = split_idx(D_, (K - 1, 438), (438, 532), (532, D_.W))
X = D_.X
m = LinearRegression().fit(X[tr], D_.y_reg[tr])
out = {}
for nm, i in [('train', tr), ('val', va), ('test', te)]:
    r = D_.y_reg[i] - m.predict(X[i])
    out[nm] = {'resid_sd': float(r.std()), 'skew': float(st.skew(r)), 'excess_kurtosis': float(st.kurtosis(r))}
r = D_.y_reg[te] - m.predict(X[te])
p = m.predict(X[te])
q = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
qi = np.digitize(p, q)
out['test_sd_by_pred_quintile'] = [float(r[qi == k].std()) for k in range(5)]
meth = np.argmax(D_.Static[D_.sr[te]][:, 2:], 1)
out['test_sd_by_method'] = [float(r[meth == k].std()) for k in range(4)]
rt = D_.sr[te]
mr = np.array([r[rt == k].mean() for k in range(D_.R)])
out['route_mean_resid_sd_over_routes'] = float(mr.std())
print(json.dumps(out, indent=1))
json.dump(out, open('results/diag_A.json', 'w'), indent=1)
