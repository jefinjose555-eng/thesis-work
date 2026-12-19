"""Validation on REAL outcomes (answers RQ3 and RQ4).
Data: the 1,518 TAWOS issues that have a logged time (timespent_hours).

RQ3  Is the risk score informative about real effort?
     Spearman rank correlation between a score and the real time spent, with a 95 % bootstrap interval and a permutation test.
     Scores compared: reduced rule-based score (status changes and links only: the extract has no reopen or assignee counts),
     number of events, status changes, links.  A shuffled score is the control (correlation about 0).
     Also: mean real time of the 25 % highest-scored issues against the other 75 %.

RQ4  Is the P85 forecast calibrated?
     'Pseudo-projects': n issues in a chain (n = 5, 10, 20); the real total is the sum of their real times.
     Forecast: P85 of the sum, simulated from a duration model fitted on a TRAINING half of the issues.
     Test: share of pseudo-projects made from the other (TEST) half whose real total is <= the forecast P85. A calibrated P85 gives about 85 %.
     Models: triangular (O, M, P = 10th, 50th, 90th percentile), bootstrap (resample training times).
     50 random splits per setting; mean coverage with 95 % interval.

Run from the repository root:   py validation_experiments.py        Outputs: validation_results.json"""
import csv, json, os
import numpy as np
D = os.environ.get('TAWOS_DIR', 'tawos_extracted')
rows = [r for r in csv.DictReader(open(f'{D}/tawos_tasks_and_links.csv')) if r['timespent_hours'] not in ('', None) and float(r['timespent_hours']) > 0]
y = np.array([float(r['timespent_hours']) for r in rows])
ev = np.array([float(r['event_count'] or 0) for r in rows]); sc = np.array([float(r['status_changes'] or 0) for r in rows])
nl = np.array([len([k for k in (r['linked_keys'] or '').replace(';', ',').split(',') if k.strip()]) for r in rows], float)
rule = (np.minimum(sc / 10, 1) + np.minimum(nl / 3, 1)) / 2
rng = np.random.default_rng(2026)
def ranks(v):
    o = np.argsort(v, kind='stable'); r = np.empty(len(v)); r[o] = np.arange(len(v))
    for u in np.unique(v):
        m = v == u
        if m.sum() > 1: r[m] = r[m].mean()
    return r
def spear(a, b): return float(np.corrcoef(ranks(a), ranks(b))[0, 1])
out = {'n_issues': len(y)}
print('REAL DATA: %d issues with logged time (median %.1f h, 85th percentile %.1f h)\n' % (len(y), np.median(y), np.percentile(y, 85)))
print('RQ3: Spearman correlation with real time spent (95% bootstrap interval; permutation p-value)')
out['rq3'] = {}
for name, v in [('reduced rule-based risk score', rule), ('number of events', ev), ('status changes', sc), ('links', nl), ('shuffled score (control)', rng.permutation(rule))]:
    rho = spear(v, y)
    bs = [spear(v[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]
    perm = np.mean([abs(spear(rng.permutation(v), y)) >= abs(rho) for _ in range(500)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    thr = np.quantile(v, .75); top = v > thr if (v > thr).sum() >= 0.1 * len(v) else v >= thr   # top quarter (ties handled)
    print('  %-32s rho = %+.2f  [%+.2f, %+.2f]  p = %.3f   mean time: top 25%% %.1f h, others %.1f h' % (name, rho, lo, hi, perm, y[top].mean(), y[~top].mean()))
    out['rq3'][name] = dict(rho=rho, ci=[float(lo), float(hi)], p=float(perm), top25_mean_h=float(y[top].mean()), other_mean_h=float(y[~top].mean()))
print('\nRQ4: calibration of the P85 forecast on pseudo-projects (target coverage = 85 %)')
SIMS, TESTP, SPLITS = 4000, 1000, 50
out['rq4'] = {}
for nt in (5, 10, 20):
    cov = {'triangular': [], 'bootstrap': []}
    for s in range(SPLITS):
        idx = rng.permutation(len(y)); tr, te = y[idx[:len(y) // 2]], y[idx[len(y) // 2:]]
        O, M, P = np.percentile(tr, [10, 50, 90])
        f_tri = np.sort(rng.triangular(O, M, P, size=(SIMS, nt)).sum(1))[int(SIMS * .85)]
        f_bs = np.sort(rng.choice(tr, size=(SIMS, nt)).sum(1))[int(SIMS * .85)]
        act = np.array([rng.choice(te, nt, replace=False).sum() for _ in range(TESTP)])
        cov['triangular'].append(float((act <= f_tri).mean())); cov['bootstrap'].append(float((act <= f_bs).mean()))
    out['rq4'][nt] = {}
    for m, v in cov.items():
        v = np.array(v); half = 1.96 * v.std(ddof=1) / np.sqrt(len(v)); out['rq4'][nt][m] = dict(coverage=float(v.mean()), ci95=float(half))
        print('  chain of %2d issues, %-10s model: coverage %.1f %% +- %.1f %%' % (nt, m, 100 * v.mean(), 100 * half))
json.dump(out, open('validation_results.json', 'w'), indent=1)
print('\nwritten: validation_results.json')