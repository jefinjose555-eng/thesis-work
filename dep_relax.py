"""Exploratory: relax dependencies (remove edges) instead of crashing tasks. Usage: python dep_relax.py FIRST LAST OUT.json  (env TAWOS_DIR)"""
import csv, json, os, sys, numpy as np
D = os.path.join(os.environ.get('TAWOS_DIR', 'tawos_extracted'), 'dag_pert_ready')
T = list(csv.DictReader(open(D + '/tasks_pert.csv'))); ids = [t['task_id'] for t in T]; idx = {t: i for i, t in enumerate(ids)}
O = np.array([float(t['optimistic_h']) for t in T]); M = np.array([float(t['most_likely_h']) for t in T]); P = np.array([float(t['pessimistic_h']) for t in T])
E = [(idx[r['source']], idx[r['target']]) for r in csv.DictReader(open(D + '/edges_dag.csv'))]
RULE = [e for e in E if e[1] - e[0] == 1 and e[0] % 3 == 0]          # sequential-rule edges (not from issue links)
N = len(ids)
def topo(edges):
    ind = [0]*N; out = [[] for _ in range(N)]
    for a, b in edges: ind[b] += 1; out[a].append(b)
    q = [i for i in range(N) if ind[i] == 0]; o = []
    while q:
        x = q.pop(); o.append(x)
        for y in out[x]:
            ind[y] -= 1
            if ind[y] == 0: q.append(y)
    return o
def sim(dur, edges):                     # dur: R x N ; returns completion times
    preds = [[] for _ in range(N)]
    for a, b in edges: preds[b].append(a)
    fin = np.zeros_like(dur)
    for j in topo(edges):
        fin[:, j] = dur[:, j] + (fin[:, preds[j]].max(axis=1) if preds[j] else 0)
    return fin.max(axis=1)
def p85(x): return float(np.sort(x)[int(len(x) * 0.85)])
def critical_edges(edges, mu):
    preds = [[] for _ in range(N)]
    for a, b in edges: preds[b].append(a)
    fin = np.zeros(N); arg = [-1]*N
    for j in topo(edges):
        best = max(preds[j], key=lambda p: fin[p]) if preds[j] else -1
        arg[j] = best; fin[j] = mu[j] + (fin[best] if best >= 0 else 0)
    j = int(fin.argmax()); path = set()
    while arg[j] >= 0: path.add((arg[j], j)); j = arg[j]
    return path
def tri(rng, R): return rng.triangular(O, P, M, size=(R, N)) if False else np.where(True, rng.triangular(O, M, P, size=(R, N)), 0)
def sample(rng, R): return rng.triangular(O, M, P, size=(R, N))   # numpy order: left, mode, right
def run(seed, cand, policy, budgets, R=2000, Rc=300):
    rng = np.random.default_rng(seed); cur = list(E); cand = set(cand); out = {}
    mu = (O + 4*M + P) / 6; Dc = sample(np.random.default_rng(1000 + seed), Rc)
    order_rand = list(rng.permutation(len(sorted(cand)))); cl = sorted(cand)
    for k in range(1, max(budgets) + 1):
        avail = [e for e in cur if e in cand]
        if not avail: break
        if policy == 'random': pick = avail[int(rng.integers(len(avail)))]
        else:
            ce = [e for e in avail if e in critical_edges(cur, mu)] or avail
            pick = min(ce, key=lambda e: p85(sim(Dc, [x for x in cur if x != e])))
        cur.remove(pick)
        if k in budgets: out[k] = p85(sim(sample(np.random.default_rng(seed * 7919 + k), R), cur))
    return out
if __name__ == '__main__':
    s0, s1, outf = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    B = [2, 5, 10, 25]; res = {'rule_edges': len(RULE), 'all_edges': len(E), 'base': {}}
    for seed in range(s0, s1 + 1):
        res['base'][seed] = p85(sim(sample(np.random.default_rng(seed * 7919), 2000), E))
        for cname, cand in (('rule', RULE), ('all', E)):
            for pol in ('greedy', 'random'):
                res.setdefault(cname + '_' + pol, {})[seed] = run(seed, cand, pol, B)
        print('seed', seed, 'done', flush=True)
    json.dump(res, open(outf, 'w'), indent=1)
