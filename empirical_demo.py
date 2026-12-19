"""Demo: where do the task durations come from? (thesis point 1: 'how do you estimate by yourself?')
Compares three ways of giving the 100 TAWOS tasks a duration, on the SAME task graph (57 dependencies):
  A) thesis values: O/M/P = 156/240/372 h for 97 of 100 tasks (a cap, not observed data)
  B) empirical three-point estimate: O,M,P = 10th, 50th, 90th percentile of the REAL logged time (timespent_hours)
  C) bootstrap: each task draws a random real logged time (no distribution assumed)
Run from the repository root:  py empirical_demo.py"""
import csv, os, random
D = os.environ.get('TAWOS_DIR', 'tawos_extracted')
tasks = [r['task_id'] for r in csv.DictReader(open(f'{D}/dag_pert_ready/tasks_pert.csv'))]
pred = {t: [] for t in tasks}
for e in csv.DictReader(open(f'{D}/dag_pert_ready/edges_dag.csv')):
    if e['source'] in pred and e['target'] in pred: pred[e['target']].append(e['source'])
order, seen = [], set()
def visit(t):
    if t in seen: return
    seen.add(t)
    for p in pred[t]: visit(p)
    order.append(t)
for t in tasks: visit(t)
real = sorted(float(r['timespent_hours']) for r in csv.DictReader(open(f'{D}/tawos_tasks_and_links.csv'))
              if r['timespent_hours'] not in ('', None) and float(r['timespent_hours']) > 0)
q = lambda p: real[int(p * (len(real) - 1))]
O, M, P = q(.10), q(.50), q(.90)
print('real logged times:', len(real), 'issues (of 17,365). Median %.1f h, 85th percentile %.1f h' % (q(.5), q(.85)))
print('empirical O, M, P (10th, 50th, 90th percentile): %.2f, %.2f, %.2f h' % (O, M, P))
def finish(draw):                    # project finish = longest path through the dependency graph
    f = {}
    for t in order:
        f[t] = max([f[p] for p in pred[t]], default=0.0) + draw()
    return max(f.values())
def p85(draw, runs=5000):
    x = sorted(finish(draw) for _ in range(runs)); return x[int(runs * .85)], sum(x) / runs
random.seed(1)
# random.triangular(low, high, mode): pass (O, P, M)
print('A) thesis values      : P85 %7.1f h   mean %7.1f h' % p85(lambda: random.triangular(156, 372, 240)))
print('B) empirical 3-point  : P85 %7.1f h   mean %7.1f h' % p85(lambda: random.triangular(O, P, M)))
print('C) bootstrap (real)   : P85 %7.1f h   mean %7.1f h' % p85(lambda: random.choice(real)))
print('Deadline used in the thesis: 100 h')