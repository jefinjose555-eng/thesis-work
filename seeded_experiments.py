"""Repeated-seed and timing experiments on the unchanged adaptive pipeline.
usage: python seeded_experiments.py tawos|synthetic FIRST_SEED LAST_SEED OUT.json
environment: POLICIES=ml,risk,cp,cr,crx (default ml,risk,cp,cr,crx); RISK_FILE, RISK_COL select another risk-score column; TAWOS_DIR points to tawos_extracted
"""
import csv, json, os, random, sys, time, io, contextlib
from collections import defaultdict
from pathlib import Path
import adaptive_pipeline as ap

mode_, s0, s1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
variant = 'v1.1'
D = Path(os.environ.get('TAWOS_DIR', 'tawos_extracted')) / 'dag_pert_ready'

TIM = defaultdict(float); CNT = defaultdict(int)
def timed(name, fn):
    def w(state):
        t = time.perf_counter(); r = fn(state); TIM[name] += time.perf_counter() - t; CNT[name] += 1; return r
    return w
_parser, _sim, _opt = ap.adaptive_parser_agent, ap.adaptive_simulation_agent, ap.optimization_decision_agent

def run(tasks, runs, max_iters=None, policy='ml', risk=None, target=100.0):
    TIM.clear(); CNT.clear()
    def optimizer(state):
        data = state['dag_metrics']; G = data['graph']; p85 = data['p85_duration']; it = state['iteration_count']
        log = list(state.get('optimization_log', []))
        cap = 2 if max_iters is None else max_iters
        if p85 > target and it < cap:
            cand = [n for n in data['topo_order'] if not G.nodes[n]['crashed']]
            if cand:
                if policy == 'cp':
                    topo = data['topo_order']; dist = {}; prev = {}
                    for n in topo:
                        pr = list(G.predecessors(n)); b = max(pr, key=lambda q: dist[q]) if pr else None
                        dist[n] = G.nodes[n]['ml'] + (dist[b] if b else 0); prev[n] = b
                    end = max(topo, key=lambda n: dist[n]); path = []
                    while end is not None: path.append(end); end = prev[end]
                    pc = [n for n in path if not G.nodes[n]['crashed']] or cand
                    ch = max(pc, key=lambda n: G.nodes[n]['ml'])
                elif policy in ('cr', 'crx'):
                    topo = data['topo_order']; dist = {}; prev = {}
                    for n in topo:
                        pr = list(G.predecessors(n)); b = max(pr, key=lambda q: dist[q]) if pr else None
                        dist[n] = G.nodes[n]['ml'] + (dist[b] if b else 0); prev[n] = b
                    end = max(topo, key=lambda n: dist[n]); path = []
                    while end is not None: path.append(end); end = prev[end]
                    pc = [n for n in path if not G.nodes[n]['crashed']] or cand
                    if policy == 'cr': ch = max(pc, key=lambda n: (risk.get(n, 0.0), G.nodes[n]['ml']))
                    else: ch = max(pc, key=lambda n: (risk.get(n, 0.0) * G.nodes[n]['ml'], G.nodes[n]['ml']))
                elif policy == 'risk': ch = max(cand, key=lambda n: (risk.get(n, 0.0), G.nodes[n]['ml']))
                else: ch = max(cand, key=lambda n: G.nodes[n]['ml'])
                G.nodes[ch]['crashed'] = True; log.append(f'{it+1}:{ch}:{p85}')
            return {'iteration_count': it+1, 'dag_metrics': {'graph': G, 'topo_order': data['topo_order']}, 'optimization_log': log, 'risk_report': 'RE-OPTIMIZING'}
        log.append(f'done:{p85}'); return {'risk_report': 'done', 'optimization_log': log}
    ap.adaptive_parser_agent = timed('parser', _parser); ap.adaptive_simulation_agent = timed('simulator', _sim)
    ap.optimization_decision_agent = timed('optimizer', optimizer)
    app = ap.build_adaptive_pipeline()
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        res = app.invoke({'raw_tasks': [dict(x, deps=list(x['deps'])) for x in tasks], 'simulation_runs': runs, 'iteration_count': 0,
                          'dag_metrics': {}, 'risk_report': '', 'optimization_log': []})
    wall = time.perf_counter() - t
    G = res['dag_metrics']['graph']
    return {'p85': res['dag_metrics']['p85_duration'], 'crashed': sum(1 for n in G.nodes if G.nodes[n]['crashed']), 'iters': res['iteration_count'],
            'log': res['optimization_log'], 'wall_s': wall, 'node_s': dict(TIM), 'node_calls': dict(CNT)}

results = []
if mode_ == 'tawos':
    deps = defaultdict(list)
    for r in csv.DictReader(open(D/'edges_dag.csv')): deps[r['target']].append(r['source'])
    tasks, risk = [], {}
    for r in csv.DictReader(open(D/'tasks_pert.csv')):
        o, m, p = float(r['optimistic_h']), float(r['most_likely_h']), float(r['pessimistic_h']); o = max(0.1, min(o, m)); p = max(m, p)
        risk[r['task_id']] = float(r['risk_score'])
        tasks.append({'id': r['task_id'], 'name': r['task_id'], 'opt': o, 'ml': m, 'pess': p, 'deps': deps.get(r['task_id'], []), 'crashed': False})
    if os.environ.get('RISK_FILE'):
        risk = {r['task_id']: float(r[os.environ['RISK_COL']]) for r in csv.DictReader(open(os.environ['RISK_FILE']))}
    for seed in range(s0, s1+1):
        for policy in (os.environ.get('POLICIES', 'ml,risk,cp,cr,crx')).split(','):
            for iters in (0, 2, 10, 25, 40):
                if iters == 0 and policy != 'ml': continue
                if os.environ.get('RISK_FILE') and (policy == 'ml' or iters == 0): continue
                random.seed(seed)
                r = run(tasks, 2000, iters, policy, risk); r.update(seed=seed, policy=('baseline' if iters == 0 else policy), iters=iters)
                results.append(r); print(variant, seed, policy, iters, r['p85'], round(r['wall_s'], 1), flush=True)
        json.dump(results, open(out, 'w'))
else:
    sys.path.insert(0, '.')
    import synthetic_generator as sg
    for seed in range(s0, s1+1):
        for n in (25, 50, 100):
            random.seed(seed*1000+n); tasks = sg.generate_synthetic_project(num_tasks=n)
            random.seed(seed*1000+n+7)
            r = run(tasks, 200, None, 'ml', None); r.update(seed=seed, n=n)
            lg = [x for x in r['log'] if x[0].isdigit()]
            r['p85_iter1'] = float(lg[0].split(':')[2]) if lg else r['p85']
            results.append(r); print(variant, seed, n, r['p85'], flush=True)
        json.dump(results, open(out, 'w'))
json.dump(results, open(out, 'w')); print('DONE')
