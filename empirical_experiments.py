"""Experiment on REAL-DATA task durations (answers: 'how do you estimate by yourself?' and 'is the risk score useful?').

Task graph: the 100-task TAWOS subgraph (57 dependencies), unchanged.
Durations come from the real logged time of TAWOS issues (timespent_hours, 1,518 issues), not from invented numbers:
  triangular : numpy triangular(O, M, P) with O, M, P = 10th, 50th, 90th percentile of the real times
  bootstrap  : each task draws a random real logged time
  conditional: each task draws a real logged time of issues with a similar number of events (4 groups by event count)
In the first two models every task has the same duration distribution, so tasks differ only by their place in the graph and their risk score.
In the conditional model tasks differ in expected duration through a real, observable property (event count).

One 'crash' = the chosen task becomes 20 % shorter (x0.8), each task at most once. Budget k = number of crashes (2, 10, 25, 40).
Policies:  none | random (mean of 30 random orders) | risk (highest rule-based risk score) | critical (task on the current longest path) | events (most events first)
Metric: project P85 (85th percentile of the simulated finish time, 2,000 runs). 10 seeds; the same random draws are used for all
policies within a seed (paired comparison). Output: 95 % confidence intervals (t-distribution, 9 degrees of freedom).

Run from the repository root:   py empirical_experiments.py            (about 1 to 2 minutes)
Outputs: empirical_results.json, empirical_results.csv"""
import csv, json, os, sys
import numpy as np
D = os.environ.get('TAWOS_DIR', 'tawos_extracted')
rows = list(csv.DictReader(open(f'{D}/dag_pert_ready/tasks_pert.csv')))
ids = [r['task_id'] for r in rows]; n = len(ids); ix = {t: i for i, t in enumerate(ids)}
risk = np.array([float(r['risk_score']) for r in rows])
pred = [[] for _ in range(n)]
for e in csv.DictReader(open(f'{D}/dag_pert_ready/edges_dag.csv')):
    if e['source'] in ix and e['target'] in ix: pred[ix[e['target']]].append(ix[e['source']])
order, seen = [], set()
def visit(t):
    if t in seen: return
    seen.add(t)
    for p in pred[t]: visit(p)
    order.append(t)
for t in range(n): visit(t)
pos = {t: k for k, t in enumerate(order)}
real = np.array(sorted(float(r['timespent_hours']) for r in csv.DictReader(open(f'{D}/tawos_tasks_and_links.csv'))
                       if r['timespent_hours'] not in ('', None) and float(r['timespent_hours']) > 0))
O, M, P = (float(np.percentile(real, q)) for q in (10, 50, 90))
allrows = list(csv.DictReader(open(f'{D}/tawos_tasks_and_links.csv')))
ev_of = {r['issue_id']: float(r['event_count'] or 0) for r in allrows}
logged = [(float(r['event_count'] or 0), float(r['timespent_hours'])) for r in allrows if r['timespent_hours'] not in ('', None) and float(r['timespent_hours']) > 0]
lev = np.array([a for a, b in logged]); lts = np.array([b for a, b in logged])
edges = np.unique(np.quantile(lev, [.25, .5, .75]))
grp_of_logged = np.digitize(lev, edges)
GROUPS = [lts[grp_of_logged == g] for g in range(len(edges) + 1)]
task_ev = np.array([ev_of[r['issue_id']] for r in rows]); task_grp = np.digitize(task_ev, edges)
events = task_ev
MODELS = {'triangular': np.full(n, (O + M + P) / 3), 'bootstrap': np.full(n, float(real.mean())),
          'conditional': np.array([GROUPS[g].mean() for g in task_grp])}
R, SEEDS, BUDGETS, NRAND = 2000, range(1, 11), [0, 2, 10, 25, 40], 30
T95 = 2.262  # t value for 95 % CI with 9 degrees of freedom

def draw(model, rng):
    if model == 'triangular': return rng.triangular(O, M, P, size=(R, n))
    if model == 'bootstrap': return rng.choice(real, size=(R, n))
    X = np.zeros((R, n))
    for g, vals in enumerate(GROUPS):
        cols = np.where(task_grp == g)[0]
        if len(cols): X[:, cols] = rng.choice(vals, size=(R, len(cols)))
    return X
def p85(X, mult):
    f = np.zeros((R, n)); Y = X * mult
    for t in order:
        s = np.max(f[:, pred[t]], axis=1) if pred[t] else 0.0
        f[:, t] = s + Y[:, t]
    return float(np.sort(f.max(axis=1))[int(R * .85)])
def longest_path_task(mu):
    best = np.zeros(n); arg = [-1] * n
    for t in order:
        b = max(pred[t], key=lambda p: best[p], default=-1)
        best[t] = mu[t] + (best[b] if b >= 0 else 0); arg[t] = b
    t = int(np.argmax(best)); path = []
    while t >= 0: path.append(t); t = arg[t]
    return path[::-1]
def choose_order(policy, k, model, rng):
    """list of tasks crashed, in order (first k)"""
    if policy == 'random': return list(rng.permutation(n)[:k])
    if policy == 'events': return sorted(range(n), key=lambda t: (-events[t], pos[t]))[:k]
    if policy == 'risk': return sorted(range(n), key=lambda t: (-risk[t], pos[t]))[:k]
    if policy in ('cr_risk', 'cr_expo'):                 # combined: risk score restricted to the current critical path
        mu = MODELS[model].copy(); done = []
        for _ in range(k):
            path = [t for t in longest_path_task(mu) if t not in done] or [t for t in range(n) if t not in done]
            key = (lambda t: risk[t]) if policy == 'cr_risk' else (lambda t: risk[t] * mu[t])
            t = max(path, key=lambda t: (key(t), -pos[t]))
            done.append(t); mu[t] *= 0.8
        return done
    mu = MODELS[model].copy(); done = []
    for _ in range(k):                                   # critical-path policy
        path = [t for t in longest_path_task(mu) if t not in done]
        t = path[0] if path else max((t for t in range(n) if t not in done), key=lambda t: mu[t])
        done.append(t); mu[t] *= 0.8
    return done
def mult_for(done):
    m = np.ones(n)
    for t in done: m[t] = 0.8
    return m

res = {}   # res[model][policy][k] = list over seeds
for model in MODELS:
    res[model] = {p: {k: [] for k in BUDGETS} for p in ('none', 'random', 'risk', 'critical', 'events', 'cr_risk', 'cr_expo')}
    for s in SEEDS:
        rng = np.random.default_rng(s); X = draw(model, rng)
        base = p85(X, np.ones(n))
        for k in BUDGETS:
            res[model]['none'][k].append(base)
            if k == 0:
                for p in ('random', 'risk', 'critical', 'events', 'cr_risk', 'cr_expo'): res[model][p][0].append(base)
                continue
            res[model]['risk'][k].append(p85(X, mult_for(choose_order('risk', k, model, rng))))
            res[model]['critical'][k].append(p85(X, mult_for(choose_order('critical', k, model, rng))))
            res[model]['events'][k].append(p85(X, mult_for(choose_order('events', k, model, rng))))
            res[model]['cr_risk'][k].append(p85(X, mult_for(choose_order('cr_risk', k, model, rng))))
            res[model]['cr_expo'][k].append(p85(X, mult_for(choose_order('cr_expo', k, model, rng))))
            res[model]['random'][k].append(float(np.mean([p85(X, mult_for(choose_order('random', k, model, rng))) for _ in range(NRAND)])))
        print('model', model, 'seed', s, 'done', flush=True)

def ci(v): v = np.array(v); return float(v.mean()), float(T95 * v.std(ddof=1) / np.sqrt(len(v)))
out, csvrows = {}, []
print('Event-count groups (cut points %s): %s logged issues each; mean real time per group: %s h' % ([float(x) for x in edges], [len(g) for g in GROUPS], [round(float(g.mean()), 1) for g in GROUPS]))
print('\nReal-data durations: O, M, P = %.2f, %.2f, %.2f h (10th, 50th, 90th percentile of %d logged times)' % (O, M, P, len(real)))
for model in MODELS:
    print('\n=== duration model:', model, '(mean final P85 in hours, 95% CI over 10 seeds) ===')
    print('crashes |  none          | random         | risk-guided    | critical-path  | most-events    | risk - random (CI)')
    out[model] = {}
    for k in BUDGETS:
        cells, d = {}, np.array(res[model]['risk'][k]) - np.array(res[model]['random'][k])
        for p in ('none', 'random', 'risk', 'critical', 'events', 'cr_risk', 'cr_expo'): cells[p] = ci(res[model][p][k])
        dm, dc = float(d.mean()), float(T95 * d.std(ddof=1) / np.sqrt(len(d))) if k else 0.0
        dd = {q: np.array(res[model][q][k]) - np.array(res[model]['random'][k]) for q in ('critical','cr_risk','cr_expo')}
        dcc = {q: (float(v.mean()), (float(T95 * v.std(ddof=1) / np.sqrt(len(v))) if k else 0.0)) for q, v in dd.items()}
        print(k, ' '.join(p + ' %.1f' % cells[p][0] for p in ('none', 'random', 'risk', 'critical', 'events', 'cr_risk', 'cr_expo')) + ' | risk-rand %+.1f+-%.1f crit-rand %+.1f+-%.1f cr_risk-rand %+.1f+-%.1f cr_expo-rand %+.1f+-%.1f' % (dm, dc, *dcc['critical'], *dcc['cr_risk'], *dcc['cr_expo']))
        out[model].setdefault('diff', {})[k] = dcc
        out[model][k] = {p: {'mean': cells[p][0], 'ci95': cells[p][1], 'per_seed': res[model][p][k]} for p in cells}
        out[model][k]['risk_minus_random'] = {'mean': dm, 'ci95': dc}
        for p in cells: csvrows.append([model, k, p, round(cells[p][0], 2), round(cells[p][1], 2)])
json.dump(out, open('empirical_results_v2.json', 'w'), indent=1)
with open('empirical_results_v2.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['duration_model', 'crashes', 'policy', 'mean_P85_h', 'ci95_h']); w.writerows(csvrows)
print('\nwritten: empirical_results.json, empirical_results.csv')
