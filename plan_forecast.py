"""Forecast a NEW project from the logged times of OLD, finished tasks (the use case of thesis Section 5.12.7).

Inputs
  history.csv : one finished task per row, column `hours` (the logged working time)
  plan.csv    : the new project, columns `task` and `depends_on` (task names separated by ';', empty if none)
Usage
  py plan_forecast.py history.csv plan.csv --deadline 250 --crashes 10
Output: P50 / P85 / P95 of the project completion time, the probability of finishing within the deadline and, if the P85 is later
than the deadline, the tasks to accelerate first (critical-path rule, each accelerated task becomes 20 % shorter) with the new P85.
Method (thesis Sections 5.12.2 and 5.12.5): every task draws a random duration from the history (bootstrap), durations are added along
the dependencies, 5,000 simulated projects, seed 1. Assumptions: the new tasks resemble the finished ones; the 20 % reduction per
accelerated task is an assumption, not a measured effect."""
import argparse, csv
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('history'); ap.add_argument('plan')
ap.add_argument('--deadline', type=float, required=True); ap.add_argument('--crashes', type=int, default=10)
ap.add_argument('--runs', type=int, default=5000); a = ap.parse_args()
hist = np.array([float(r['hours']) for r in csv.DictReader(open(a.history)) if r['hours'].strip() and float(r['hours']) > 0])
rows = list(csv.DictReader(open(a.plan))); names = [r['task'].strip() for r in rows]; ix = {t: i for i, t in enumerate(names)}
n = len(names); pred = [[ix[d.strip()] for d in (r['depends_on'] or '').split(';') if d.strip()] for r in rows]
order, seen = [], set()
def visit(t):
    if t in seen: return
    seen.add(t)
    for p in pred[t]: visit(p)
    order.append(t)
for t in range(n): visit(t)
X = np.random.default_rng(1).choice(hist, size=(a.runs, n))
def finish(mult):
    f = np.zeros((a.runs, n)); Y = X * mult
    for t in order: f[:, t] = (np.max(f[:, pred[t]], axis=1) if pred[t] else 0.0) + Y[:, t]
    return np.sort(f.max(axis=1))
def report(f, label):
    print('%-26s P50 %7.1f h   P85 %7.1f h   P95 %7.1f h   P(finish within %.0f h) = %.0f %%' % (
        label, f[int(a.runs * .5)], f[int(a.runs * .85)], f[int(a.runs * .95)], a.deadline, 100 * (f <= a.deadline).mean()))
print('History: %d finished tasks (median %.1f h). Plan: %d tasks, %d dependencies.' % (len(hist), np.median(hist), n, sum(len(p) for p in pred)))
f0 = finish(np.ones(n)); report(f0, 'Current plan:')
if f0[int(a.runs * .85)] <= a.deadline: print('With 85 % confidence the plan meets the deadline. No acceleration needed.')
else:
    mu = np.full(n, hist.mean()); done = []
    for _ in range(a.crashes):
        best = np.zeros(n); arg = [-1] * n
        for t in order:
            b = max(pred[t], key=lambda p: best[p], default=-1); best[t] = mu[t] + (best[b] if b >= 0 else 0); arg[t] = b
        t = int(np.argmax(best)); path = []
        while t >= 0: path.append(t); t = arg[t]
        cand = [t for t in path[::-1] if t not in done]
        if not cand: break
        done.append(cand[0]); mu[cand[0]] *= 0.8
    mult = np.ones(n); mult[done] = 0.8
    report(finish(mult), 'After %d accelerations:' % len(done))
    print('Accelerate first (extra people, less scope, or split the task):', ', '.join(names[t] for t in done))
print('Assumes the new tasks resemble the finished ones; the 20 % reduction per task is an assumption.')
