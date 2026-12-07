import hashlib, json, time, random, csv, numpy as np
rows = list(csv.DictReader(open('./dataset/weekly_route_operations.csv')))
canon = lambda r: json.dumps(r, sort_keys=True, separators=(',', ':')).encode()
recs = [canon(r) for r in rows]
N = len(recs)
H0 = b'\x00' * 32


def commit(recs):
    digs = []
    prev = H0
    lat = []
    for r in recs:
        t = time.perf_counter()
        h = hashlib.sha256(r + prev).digest()
        lat.append(time.perf_counter() - t)
        digs.append(h)
        prev = h
    return (digs, lat)


def verify(recs, digs):
    prev = H0
    for i, r in enumerate(recs):
        if hashlib.sha256(r + prev).digest() != digs[i]:
            return i
        prev = digs[i]
    return -1
t = time.perf_counter()
digs, lat = commit(recs)
tc = time.perf_counter() - t
t = time.perf_counter()
bad = verify(recs, digs)
tv = time.perf_counter() - t
res = dict(n_records=N, commit_total_s=tc, commit_us_per_record_mean=float(np.mean(lat) * 1000000.0), commit_us_p95=float(np.percentile(lat, 95) * 1000000.0), commit_records_per_s=N / tc, verify_total_s=tv, verify_us_per_record=tv / N * 1000000.0, verify_records_per_s=N / tv, false_alerts_on_untampered=int(bad != -1))
random.seed(0)
trials = 300
det = 0
exact = 0
for _ in range(trials):
    k = random.randrange(N)
    r = json.loads(recs[k])
    fld = random.choice(list(r.keys()))
    r[fld] = r[fld] + '0' if random.random() < 0.5 else r[fld][:-1] + ('1' if r[fld][-1:] != '1' else '2')
    mod = list(recs)
    mod[k] = canon(r)
    b = verify(mod, digs)
    det += b != -1
    exact += b == k
res.update(tamper_trials=trials, tamper_detected=det, tamper_localised_exactly=exact)
t = time.perf_counter()
for _ in range(10000):
    k = random.randrange(1, N)
    ok = hashlib.sha256(recs[k] + digs[k - 1]).digest() == digs[k]
res['single_record_check_us'] = (time.perf_counter() - t) / 10000 * 1000000.0
json.dump(res, open('results/chain.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
